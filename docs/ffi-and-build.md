# C++ FFI and build system

## Purpose & when to use

Tyr executes tensors through a hand-written C++ bridge in `cc/` that wraps
libtorch (`torch::Tensor`) in Lean external objects, and a `lakefile.lean` that
compiles that bridge into `cc/build/libTyrC.so` and links every Lean executable
against it plus libtorch. Read this chapter when you add a new `@[extern]`
binding, debug a link or runtime-library failure, hunt a tensor leak, or port
the build to a new platform or GPU target. Day-to-day usage of the resulting
API is covered by the tensor and autodiff guides; this chapter is about the
boundary itself.

## Architecture & main abstractions

### The tensor contract

The native carrier is opaque. Public tensors index it with a specification
(`Tyr.Core.FFI.Basic.Types` and `Tyr.Core.FFI.Basic`):

```lean
abbrev Shape := Array UInt64

inductive DeviceKind where
  | CUDA : UInt64 → DeviceKind
  | CPU
  | MPS

-- Device.Valid admits CPU directly; accelerator validity is opaque and
-- established by the native IO acquisition boundary.
def Device := { kind : DeviceKind // Device.Valid kind }

opaque TSpec : NonemptyType
def RawTensor : Type := TSpec.type
```

`Device.CPU` is available directly. `Device.cuda index : IO Device` and
`Device.mps : IO Device` check availability before returning an accelerator
placement. The validity proof erases; native calls still receive the existing
tagged device representation. `DeviceKind` is descriptive metadata and cannot
be used where an acquired device is required.

`Tensor σ` uses a private opaque carrier indexed by `StaticSpec`. It has no
public constructor or structural recursor, and different indices are not
definitionally interchangeable. `Tensor.raw` exposes the unindexed handle;
`Tensor.ofRaw!` admits it only after checking native shape, dtype, and concrete
device, and aborts on a mismatch. Every index is required and exact. Runtime-selected dtypes and devices remain in dependent
packages rather than weakening the tensor contract. `zerosFor` accepts a
specification with `DType.ConstantSupported` evidence and supplies the native
zero factory.

Runtime representation casts are private **unsafe** implementations behind
opaque public declarations. Their safety does not depend on name privacy:
safe Lean code cannot use them even if it discovers their private names.
`tests/Tests/TestTensorConstruction.lean` checks attempted construction, record
updates, index conversion, tactic-based construction, and private implementation
access, alongside checked native admission. These are runtime metadata checks,
not kernel proofs about LibTorch's implementation.

At runtime, `RawTensor` is a Lean external object whose payload is a raw
`c10::TensorImpl*`. The external class is registered with a finalizer that
decrements the intrusive pointer (`cc/src/tyr.cpp`). Three functions
govern ownership across the boundary — declared in the 15-line header
`cc/include/tyr_tensor.h`, defined in `cc/src/tyr.cpp`:

```cpp
// Borrow a tensor from Lean: incref + reclaim → scoped owning torch::Tensor.
torch::Tensor borrowTensor(b_lean_obj_arg o);       // tyr.cpp

// Transfer a new tensor to Lean: incref, wrap in external, count it live.
lean_object* giveTensor(torch::Tensor t);           // tyr.cpp

// Alias of giveTensor, kept for backward compatibility.
lean_object* fromTorchTensor(torch::Tensor t);      // tyr.cpp
```

The lifecycle is: C++ creates a tensor → `giveTensor` hands Lean one owning
intrusive ref; Lean passes it back → `borrowTensor` increfs and reclaims a
`torch::Tensor` that decrefs on scope exit; Lean's GC finalizes the external
object → `deleteTorchTensorFinalize` releases Lean's ref. A global
`std::atomic<int64_t> g_live_lean_tensors` (`cc/src/tyr.cpp`) counts
tensors currently handed to Lean. This counter does not include leaked Lean
shape arrays, options, or other arguments; their ownership needs separate checks.

Lean-side ownership conventions, documented in the `cc/src/tyr.cpp` header
comment: `lean_obj_arg` parameters are owned — the callee must `lean_dec` them
(typical for shape arrays); `b_lean_obj_arg` parameters are borrowed — never
`lean_dec`, use `borrowTensor`. Release unused owned arguments before any
throwable work. For arguments that must be parsed, use scoped ownership so
exceptions and early returns release them too. The bulk elementwise macros
borrow their tensors and invoke libtorch directly:

```cpp
#define BINOP_FUN(F) \
lean_object* lean_torch_tensor_##F(b_lean_obj_arg a, b_lean_obj_arg b) { \
  auto a_ = borrowTensor(a); \
  auto b_ = borrowTensor(b); \
  auto c_ = torch::F(a_, b_); \
  return fromTorchTensor(c_); \
}
BINOP_FUN(add) BINOP_FUN(sub) BINOP_FUN(mul)
```

`getDevice` (`cc/src/tyr.cpp`) maps the `Device` constructors by tag —
0 = `CUDA idx`, 1 = `CPU`, 2 = `MPS` (with a `std::call_once` MPS warmup on
Apple). Unsupported MPS requests and CUDA indices outside the native range
are rejected.

`tests/suites/native/run.py --tests tensor_ownership` checks reference counts across
successful calls and native exception paths. It also checks that borrowed
tensor handles remain valid. The generated FFI header cannot enforce owned
versus borrowed arguments: `lean_obj_arg` and `b_lean_obj_arg` are both
`lean_object*`.

### Generated FFI header

Every `@[extern]` of `Tyr` lives under `Tyr/Core/FFI/`, the `TyrFFI` library,
together with the types they use. It is not precompiled, so it builds before
`libTyrC`. The `libtyr` target runs `GenerateFfiHeader` over it, writing
`cc/src/generated/tyr_ffi.h` from Lean's compiled extern declarations, and
`cc/src` and `cc/tools` include that header. A C++ definition whose signature
differs from its Lean declaration is a compile error.

The header can only check definitions that Lean declares. After linking,
`GenerateFfiHeader --check-exports` therefore lists the `lean_*` symbols that
`libTyrC` exports (`nm`) and fails the build on any that is not a `TyrFFI`
extern. A native helper that Lean does not call
must be `static` or carry a name outside the `lean_` prefixes that
`cc/map/libTyrC.map` exports.

The header also defines `tyr::lean::DType`, `tyr::lean::DeviceKind` and
`tyr::lean::ReduceOp`, the constructor tags of those Lean inductives, and their
constructor counts.
`cc/include/tyr_tensor_metadata.h` maps them to LibTorch types; `static_assert`s
require one dtype entry per constructor in Lean's order and a distinct
ScalarType per entry, so reordering, inserting, or renaming a constructor fails
to compile instead of silently mapping the wrong dtype. `DType` has only
nullary constructors, so it crosses the ABI as its `uint8_t` tag in both
directions: `RawTensor.dtype` reads a tag, and casts and conversions send one.
Dtype names exist only in Lean. SafeTensors headers are parsed and written by
`Tyr.IO.SafeTensors.File`, with names and element widths from
`DType.safeTensorFormat?`; native code only reads and writes tensor bytes, and
checks each byte count against LibTorch's element size.

### Consuming tensor updates

Value updates receive their destination as an owned `lean_obj_arg`, acquire a
native owning handle, and release the consumed Lean reference before inspecting
native ownership. A surviving Lean alias keeps its external wrapper and that
wrapper's native reference alive. Native uniqueness can therefore rule out
surviving Lean aliases after this handoff without synchronizing the two counters.
Borrowed sources continue to use `borrowTensor` and must not be decremented.

TensorImpl uniqueness alone does not establish exclusive storage ownership.
The reuse path also checks storage and version ownership and excludes views,
autograd metadata, weak observers, and foreign storage. Only CPU and CUDA
allocations from the device's registered LibTorch allocator satisfying these
checks are reused. Other inputs are copied before writing. Every value update
returns its resulting tensor; callers must retain that result. The typed adapter
admits the result with `Tensor.ofRaw!`, without keeping the original tensor as a
fallback.

A reference count shows who holds a buffer, not who is still reading it. On
CUDA a kernel is queued, not finished, when its call returns. Reuse is safe
because every reader is ordered before the write: Tyr queues all work on the
device's current stream and creates no streams of its own; LibTorch's
cross-device `copy_` joins the current streams of both devices; its CPU-CUDA
`copy_` without `non_blocking`, the only form Tyr uses, synchronizes. An
asynchronous collective reads and writes its tensors until `wait`, so
`tyr_distributed.cpp` holds them with its pending work item; until then they are
not unique and an update copies them.

Gradient accumulation remains explicit mutable state: backward, clipping, and
`zeroGrad` are IO operations, and `gradOf` returns an independent snapshot in IO.
`zeroGrad` defaults to releasing `.grad` (`setToNone := true`), including the
reference cycle possible after higher-order backward. False zeros an existing
gradient buffer. Use `Tensor.grad` for higher derivatives without accumulation.
`setRequiresGrad` is also effectful. Pure constant factories create tensors
without gradient identity; use `Tensor.parameter` or
`TensorStruct.makeLeafParams` to create independent trainable leaves. Repeating
an equal pure allocation may share its result, so pure factories do not promise
fresh storage. `Data.cloneInferenceIO` supplies an independent detached copy
when storage freshness is required.

Pure forward computations may also be shared. Public backward operations and
`Tensor.grad` consume saved intermediates by default, matching PyTorch. The
`retainGraph : Option Bool` argument defaults to `createGraph` (itself false).
Explicit retention permits another backward pass; the final pass can release
saved state while tensor values remain readable. Repeating a pure expression does
not guarantee a fresh graph, and reuse of consumed saved state returns an IO error.
`TensorStruct.grad` computes all leaf gradients in one engine invocation, so a
tree traversal does not require a retaining backward for each leaf.
`tests/Tests/TestAutogradIdentity.lean` and `tests/suites/native/run.py --tests autograd_lifetime`
cover default release, explicit retention, higher derivatives, and tree gradients.

Pure attention exports always pass literal zero dropout to native SDPA and do
not accept a dropout probability. The typed adapters carry dtype and head
requirements as types and proofs; a native error aborts through Tyr's fatal
error report. Configurable attention dropout uses separate native IO exports
and typed `attentionIO`, `attentionGQAIO`, `attentionGQAMaskIO`,
`attentionGQAQKVIO`, and `attentionWindowIO` adapters.
These take required dropout and training arguments after the tensor operands.
Evaluation uses zero dropout; training retains the configured probability.
The IO adapters validate the original probability as finite and in `[0, 1]`
before selecting either mode, so invalid configuration also fails in evaluation.
An IO caller must bind that operation rather than wrap a pure stochastic call
in `pure`. The sampled mask stays in the native autograd graph for backward.
The GPU wrappers and GPT example follow this split; GPT evaluation disables
attention dropout as well as its residual and embedding dropout.
Zero dropout removes this RNG dependency, without promising cross-device or
cross-kernel bitwise reproducibility.

Inference uses explicit values, without a thread-local gradient-mode scope:

```lean
let inferenceModel := TensorStruct.detach model
let inferenceInput := Tensor.detach input
let output := forward inferenceModel inferenceInput
```

Detach every floating input that can carry gradients, including cached
activations and auxiliary embeddings. Detaching only the output still constructs
the forward graph. Generic callbacks must receive detached model parameters
explicitly; a wrapper cannot detach parameters hidden in a closure. The former
public `no_grad` / `noGrad` scopes and ambient mode setters are removed because
Lean may move or share pure expressions across IO actions. Native guards remain
local to specific operations such as gradient snapshots and cache copies, where
the operation's semantics explicitly require detached results.

`tests/suites/native/run.py --tests tensor_values` checks actual exported operations against
Lean aliases, native aliases, storage views, weak observers, and saved autograd
inputs. It also verifies unique CPU reuse and gradient snapshot stability.
The Lean regressions cover returned-value use, metadata checks, and effect order.

### Error strategy

Native result carriers must match the Lean declaration on every path.
`tests/suites/ffi/check_ffi_recovery.py` checks every extern of `TyrFFI` whose
result is `IO` or `Except`, except those of `OwnedKV` and the Apple audio
bindings. It reads them from `.lake/build/ffi/tyr_ffi_results.tsv`, which
`GenerateFfiHeader --results` writes from the compiled declarations during
`lake build`, so it runs after a build. It requires every native implementation, including
inactive platform branches, to enter the common exception guard before doing
C++ work; reviewed fixed platform-unavailable stubs are checked separately.
Both Arrow-enabled and Arrow-disabled Parquet implementations use the guard,
including error-message construction. Other native subsystems remain outside
this source gate's reviewed scope.
`RawTensor.transpose` returns `Except String RawTensor`; `Tensor.transpose`
takes axis proofs instead.
`Tensor.randint` reports invalid bounds and device failures through `IO.Error`.
The native `randn`/`rand` factories and dropout also catch failures at their IO boundary;
those random factories enable requested gradients after device transfer so their
results remain leaf parameters.
`tests/suites/native/run.py --tests tensor_errors` exercises success and failure carriers,
including borrowed-reference preservation and cleanup on invalid input.

Typed operations take their preconditions in their types and call unguarded
native exports through `!` variants; a libtorch error aborts through Tyr's fatal
error report. Each typed result is still admitted against its full
specification. `svdReduced?` and `matrixLog?` return only data failures (a factorization that
does not converge, a matrix with no real logarithm) as errors; a contract
violation or a missing kernel aborts. `crossEntropy` and `crossEntropyNone` validate
target labels in the native call against the class range, allowing the default
ignored label `-100`, before dispatching the loss kernel. The convolution
adapters `conv1d`, `conv2dBias`, `conv1dGroups`, and `convTranspose1d` take their
parameter requirements as `ConvValid`, `ConvGroups`, and `ConvTransposeValid`
proofs.

Vector indexing validates index bounds natively before accelerator dispatch, so
an invalid index never reaches a device-side indexing assertion; the plain
export aborts and the checked export returns the error. Token-byte totals use
the checked export together with checked transfer, reduction, and scalar
extraction. Equal-rate audio resampling retains the borrowed input
array before returning it, preserving ownership of its boxed Float values.
The resampler computes its output length with checked integer arithmetic before
narrowing it or allocating output storage, and its native body returns C++ failures through
`IO.Error`. The runtime-service exports in `Tyr.Core.Torch` use the same exception
guard. `tests/suites/native/run.py --tests torch_recovery` exercises the
resampler size failures, borrowed arrays, and runtime error carriers.

All distributed and polar IO exports enter the common guard. Process-group initialization checks port, rank, world size,
and backend availability before rendezvous, then publishes state only after
construction succeeds. CUDA device indices are checked before narrowing on every
build. Synchronous collective success carries a boxed UInt64 zero; asynchronous
success carries the pending-work handle. Polling is observational: it retains
handles for synchronization and reports completed failures or unknown IDs.
Waiting consumes the handle even when the backend reports an error or abort.
Teardown attempts every pending wait and resets
the group and store before reporting its first error. `withDistributed` attempts
cleanup after both successful and failed actions, preserving the action's error
if cleanup also fails. `tests/suites/native/run.py --tests distributed_recovery` checks ABI
carriers and invalid metadata against the library, plus work-lifecycle errors
with a fake backend. The separate two-rank Gloo lane checks collective values,
successful cleanup, reinitialization, and cleanup after an action error. These
CPU checks do not qualify NCCL or GPU stream behavior.

STFT preserves its IO error contract even for invalid native FFT parameters.
Apple image and video preprocessing catches C++ failures at each IO entry point;
temporary native media resources are released during unwinding.
Deterministic `zeros`, `ones`, and `eye` factories are pure values, including
their specification-based variants. Accelerator placements are acquired in IO;
dtype/device support for constant construction is carried by the erased
`DType.ConstantSupported` class. Runtime acquisition validates the actual
conversion paths and exact zero/one values before issuing evidence, with a
static fast path for known supported pairs. Dtype recognition and an existing
tensor do not establish constant factory support. Parameter creation and explicit inference
cloning remain IO operations when a caller needs fresh trainable identity or
independent mutable storage.

These adapters check operation preconditions before native execution. Equal
concrete device indices tie tensors to the same placement; checked FFI adapters
validate native metadata as well. Binary arithmetic
permits CPU rank-zero operands on another device; matrix multiplication and
concatenation require equal actual devices. Selection validates its separate
native scalar relocation rule. Metadata checks and static witnesses describe
valid inputs and result claims; they do not prove backend kernel availability
or the C++ implementation itself. The [typed guide](core/typed.md#device-compatibility)
describes these contracts and their tests.

Many pure ops are unguarded. Type indices do not validate native execution;
typed adapters check metadata at selected boundaries. A global
`std::terminate` handler (`cc/src/tyr.cpp`)
prints the pending `c10::Error`'s user-facing text and aborts, instead of
dumping libtorch's backtrace. Set `TYR_VERBOSE_ERRORS=1` for the full report.
IO entry points such as safetensors, parquet, and process groups catch and
return `lean_io_result_mk_error` values instead. A native exception must be
caught before crossing a generated Lean call frame: Lean's reference-count
cleanup does not run during C++ stack unwinding. Two sites carry workarounds
for a libc++abi/libstdc++ exception-ABI mismatch (Lean's toolchain vs.
libtorch's): `lean_torch_manual_seed` seeds only the CPU generator, and CUDA
synchronization calls `cudaDeviceSynchronize` via cudart directly
(`cc/src/tyr.cpp`). `tests/Tests/FfiCrashProbe.lean` probes this failure mode and the abort of
`Tensor.ofRaw!` on a handle that contradicts its spec (own `ffi_crash_probe`
exe, not part of the test suite).

`TensorStruct.functionalGrad` invokes a pure Lean callback with fresh detached
autograd leaves and returns detached first derivatives. It releases saved
intermediates in its private backward traversal: native `autograd::grad` executes
only paths to the requested fresh leaves, so older captured graph branches are
not consumed. Native regressions cover repeated calls and later differentiation
of captured graphs. Setup and gradient-engine
failures return the raw API's `Except.error`; the typed convenience API uses
Lean's panic mechanism for that error carrier. Missing leaves or invalid leaf
metadata abort through `nativeInvariantFailure` during tree reconstruction.
The callback must return normally. A native exception from an
unguarded pure operation inside a compiled callback terminates with an explicit
diagnostic, because returning after unwinding generated Lean frames would leave
their owned references unreleased. Interpreter callback exceptions are also
unrecoverable. This API does not make arbitrary pure native failures recoverable.
`tests/suites/native/run.py --tests functional_grad_callback` checks normal derivatives, recoverable
setup/result errors without leaks, and fatal callback errors in separate processes.

### Translation units in `cc/src`

| File | Exports | Bound from |
|---|---|---|
| `tyr.cpp` | `lean_torch_*` entry points: creation, elementwise, reductions, shape ops, linalg, norms, autograd, safetensors, sampling, soxr resampling | `Tyr.Core.FFI.RawTensor` and its adapter submodules |
| `tyr_distributed.cpp` | `lean_torch_dist_*` c10d wrappers (TCPStore, NCCL/Gloo, async work handles) | `Tyr/Core/FFI/Distributed.lean` |
| `tyr_polar.cpp` | `lean_torch_xxt`, `ba_plus_cAA`, `newton_schulz_step`, `polar_express`, `muon_orthogonalize`, `cautious_update` | manifold/optimizer modules |
| `tyr_parquet.cpp` | `lean_parquet_*` Arrow/Parquet readers | `Tyr/Core/FFI/Parquet.lean` |
| `tyr_http.cpp` | `lean_tyr_http_download_once`, `lean_tyr_sha256_of_file`: HTTPS over cpp-httplib and Mbed TLS, root certificates compiled in | `Tyr/Core/FFI/Http.lean`, `Tyr/Core/FFI/Sha256.lean` |
| `tyr_archive.cpp` | `lean_tyr_archive_extract_zip`, `lean_tyr_archive_extract_tar_gz` over miniz | `Tyr/Core/FFI/Archive.lean` |
| `tyr_gated_delta.cpp` | `lean_torch_{chunk,recurrent}_gated_delta_rule` linear attention | `Tyr/Core/FFI/GatedDelta.lean` |
| `tyr_media.cpp` | `lean_tyr_media_*` image and video files to RGB24 pixels over FFmpeg | `Tyr/Core/FFI/Media.lean` |
| `tyr_audio.cpp` | `lean_tyr_audio_*` microphone capture and tones over miniaudio | `Tyr/Core/FFI/AudioInput.lean`, `Tyr/Core/FFI/AudioOutput.lean` |
| `apple_*.mm` (Darwin only) | MPS probing, VL image/video preprocessing | the media and device modules |
| `tyr_media_stub.cpp` | non-Apple error stubs for the media entry points | same |

Only `tyr_gated_delta.cpp` includes `cc/include/tyr_tensor.h`; the other units
forward-declare the three helpers themselves.

### Build orchestration in `lakefile.lean`

`target libtyr` in `lakefile.lean` is the hub. It:

0. Checks the configured CUDA choice against the fetched wheels. The choice is
   made once with `lake -R -Kcuda=<toolkit>` (CUDA) or plain `lake -R` (CPU);
   Lake keeps it until the next `lake -R`, and the lakefile reads it as
   `cudaHome?`. If it disagrees with `external/wheels/torch` (fetched by
   `deps/fetch.sh cpu|cuda`), or the toolkit has no `bin/nvcc`, the build stops
   with the command to run. `-Kgpu` is required with `-Kcuda` and rejected
   without it. It then passes `CUDA_HOME` and `GPU` to every `make` call
   (unset for CPU); the Makefile does no CUDA detection of its own and derives
   the architecture flags from `GPU`.
1. Writes `cc/src/generated/tyr_ffi.h` (all builds; see "Generated FFI header"
   above) by running the `GenerateFfiHeader` executable over every `TyrFFI`
   module. It imports only `Lean` and links no `libTyrC`, and `TyrFFI` is not
   precompiled. Lake reruns it when it or a `TyrFFI` module's `.olean` changes.
2. Runs `make -jN -C cc dylib` on every build (`N` = `TYR_MAKE_JOBS`, or the
   CPU count); a no-op run takes well under a second. Make alone decides what
   to recompile. The target's trace is the content of `libTyrC`, so if it is
   unchanged (e.g. after a comment-only edit) nothing downstream relinks.
3. Checks `libTyrC`'s exports against the `TyrFFI` externs
   (`GenerateFfiHeader --check-exports`; see "Generated FFI header" above).

Make uses compiler dependency files for C, C++, Objective-C++, and CUDA, so
header changes rebuild their consumers. `cc/build/build-flags.txt` lists every
value that affects compiled output (compilers, flags, GPU, selected
objects); objects depend on it, and it is rewritten only when its content
changes, so a changed flag rebuilds and an unchanged one does not. The inexpensive regression command
`python3 tests/suites/make/test_native_build.py` exercises these rules with tiny sources
in a temporary checkout: header edits, architecture switches, renamed headers, and
clean/incremental output agreement. It does
not compile LibTorch or CUDA and does not modify workspace build artifacts.

The Makefile takes every native dependency from `external/` — libtorch
(`external/wheels/torch`), soxr (built from the `external/git/soxr` checkout without
cmake), Gloo headers (`external/git/gloo`, pinned to the wheel's matching
PyTorch submodule revision), Arrow/Parquet (`external/wheels/pyarrow`, linked by the file names the
wheel provides, e.g. `libarrow.so.2500`), cpp-httplib, Mbed TLS, miniz, miniaudio and zlib (`external/git/`, built into
static archives; Mbed TLS with its threading layer), FFmpeg (`external/git/ffmpeg`, configured with
only the decoders and demuxers tyr reads and installed as static archives under `cc/build/ffmpeg`), the certifi root certificates (compiled into the
library), and the CUDA runtime and NCCL (`external/wheels/nvidia`, CUDA
variant only); `deps/fetch.sh` populates them. It probes only Lean
(`lean --print-prefix`) and the CUDA toolkit (`nvcc`). GPU targets are a table
in `cc/Makefile`: `GPU` (from `-Kgpu`) selects SASS —

| `GPU` | compute / sm |
|---|---|
| `A100` | `compute_80a` / `sm_80a` |
| `H100` (default) | `compute_90a` / `sm_90a` |
| `B200` | `compute_100a` / `sm_100a` |
| `B300` | `compute_103a` / `sm_103a` |
| `GB10` | `compute_121` / `sm_121` |

A CUDA build compiles `cc/src/tyr_laguna_moe.cu` for the selected target.

Lean code is compiled and linked with Lake's bundled clang, and `cc/` is
built with the system compiler. The two meet at a shared library:
`make -C cc dylib` links `cc/build/libTyrC.so` (`.dylib` on macOS) against
libtorch, Arrow/Parquet, soxr and, for a CUDA build, the CUDA runtime, with
run paths relative to `cc/build`. It does not link the Lean runtime; its
`lean_*` references resolve from the executable or the `lean` process that
loads it (`-undefined dynamic_lookup` on macOS). Because the system glibc and
libstdc++ stay behind `libTyrC`, the Lean toolchain's older glibc never has to
resolve them. It exports only the functions Lean calls (`lean_torch_*` and a
few other `lean_<prefix>_*` groups; a new FFI prefix must be added to both
lists) (`cc/map/libTyrC.map`, `cc/map/libTyrC.exports` on macOS). Its copies of C++ template code and of soxr stay private, so they never
stand in for libtorch's own.

The package lists `` `@/libtyr `` in `moreLinkLibs`, so Lake links it into
every executable and precompiled module library. `packageLinkArgs` adds only a
run path to `cc/build` (`tyrCRPathArgs`) and, on Linux,
`linuxRuntimeIsolationLinkArgs`. Lean links executables with `-rdynamic`, so
every library the Lean runtime links statically is exported and would override
libtorch's copy: `-l:libgcc_s.so.1` ahead of the bundled linker's `-lunwind`
keeps libgcc's exception unwinder (LLVM's crashes on libtorch exceptions), and
`-Wl,--exclude-libs,libuv.a` keeps Lean's libuv from replacing the one bundled
in `libtorch_cpu` (its TCPStore). The four
`lean_lib`s are `Tyr` (default target, precompiled, links `libTyrC`),
`TyrFFI` (the `@[extern]` declarations; not precompiled), `Tests`
and `Examples`, plus the `lean_exe` targets. `TyrFFI` is
declared after `Tyr` because Lake gives a module to the last declared library
whose roots match it.

### Running executables

Executables land in `.lake/build/bin/` and find `libTyrC` through a run path
relative to the binary (`$ORIGIN/...` on Linux, `@loader_path/...` on macOS);
`libTyrC` finds libtorch and Arrow the same way, so the checkout can move as
long as `external/` moves with it. No `LD_LIBRARY_PATH` is needed, with one
exception: a compiler newer than the system's (e.g. a gcc loaded as a cluster
module) builds `libTyrC` against its own libstdc++, which the loader finds only
while that module is loaded. `cc/tools/check_libstdcxx.sh` warns about this
right after linking `libTyrC`.

Run executables with `lake exe <Exe> [args]` (builds it if needed) or
`lake env .lake/build/bin/<Exe> [args]` (no rebuild); both set Lean's module
search path, which executables using the interpreter need.

### Configuration

Build configuration is a set of Lake options (`get_config?` in the lakefile),
given together on `lake -R`. Lake keeps them until the next `lake -R`, which
replaces all of them:

| Option | Effect |
|---|---|
| `-Kcuda=<toolkit>` | CUDA build with this toolkit, which must contain `bin/nvcc`. Without it: CPU build (CUDA kernels replaced by stubs). Checked against the libtorch from `deps/fetch.sh` |
| `-Kgpu=<name>` | with `-Kcuda`, required: GPU to build kernels for, `H100`, `A100`, `B200`, `B300` or `GB10` |

Environment variables for a single build:

| Variable | Effect |
|---|---|
| `TYR_MAKE_JOBS` | parallel jobs for the native `make` build (default: CPU count) |
| `TYR_EXTERNAL_DIR` | shared external dependency root (`wheels/` and `git/`; default: `<tyr>/external`). Honored by `deps/fetch.sh`, `lakefile.lean`, and `cc/Makefile` so downstream Lake packages can share one fetched dependency tree |
| `NCCL_ROOT` | NCCL discovery hint (Makefile) |

### Using Tyr from another Lake package

External Lean packages can depend on Tyr via `require tyr from ...` in their
`lakefile.lean` / `lakefile.toml`:

1. **Runtime library discovery (`lake exe` / `lake env`)**: `target libtyr`
   stages a relative symlink from `cc/build/libTyrC.{dylib,so}` into
   `.lake/build/lib/` (`pkg.sharedLibDir`), which Lake automatically adds to
   `DYLD_LIBRARY_PATH` / `LD_LIBRARY_PATH`. Downstream executables launched via
   `lake exe` or `lake env` therefore resolve `libTyrC` without extra rpath
   configuration.
2. **Linux runtime isolation for downstream executables**: Lake does not
   propagate a dependency package's `package.moreLinkArgs` into downstream
   `lean_exe` targets. On Linux, downstream packages that catch libtorch C++
   exceptions or use Gloo `TCPStore` should add:

   ```lean
   moreLinkArgs :=
     if System.Platform.isOSX then #[]
     else #["-l:libgcc_s.so.1", "-Wl,--exclude-libs,libuv.a"]
   ```

3. **Sharing fetched native dependencies**: populate one tree with
   `TYR_EXTERNAL_DIR=/path/to/external deps/fetch.sh cpu` (or `cuda`), then
   build downstream packages with `TYR_EXTERNAL_DIR=/path/to/external lake build`.
4. **Downstream native C/C++ extensions**: `libTyrC` exports a minimal C ABI
   (`tyr_c_borrow_tensor_impl`, `tyr_c_give_tensor_impl`,
   `tyr_c_tensor_external_class`) declared in `cc/include/tyr_c_api.h`, with
   header-only C++ wrappers (`tyr::ext::borrowTensor` / `tyr::ext::giveTensor`)
   in `cc/include/tyr_ext.h`. Downstream packages with their own CUDA/C++ shared
   libraries can link against `libTyrC` and interoperate with `RawTensor`
   handles without exposing C++ symbols from `libTyrC`.

### `scripts/` overview

- `scripts/nanochat/speedrun.sh` — nanochat's speedrun with Tyr's executables
  under `torchrun`.
- Conventional-commit hooks and their checker live in `.githooks/`.
- Python helpers — `qwen3tts_*.py` (run them in
  the repo's `.venv`, not a global Python).

## Key APIs

C++ side, what you touch when adding a binding (`cc/src/tyr.cpp`):

| Function | Purpose |
|---|---|
| `borrowTensor(b_lean_obj_arg)` :165 | borrowed Lean tensor → owning `torch::Tensor` |
| `giveTensor(torch::Tensor)` :190 | new tensor → owned Lean external (counts live) |
| `fromTorchTensor` :200 | alias of `giveTensor` |
| `getShape(b_lean_obj_arg)` :204 | Lean `Shape` array → `std::vector<int64_t>` |
| `getDevice(b_lean_obj_arg)` :212 | Lean `Device` → `torch::Device` |
| `mkIoUserError` / `mkC10IoError` :234-244 | wrap errors as `IO.Error` results |
| `lean_torch_get_live_tensors` :307 | leak gauge, bound as `Tyr.get_live_tensors` |

Lean side (`Tyr.Core.Torch`):

```lean
@[extern "lean_torch_get_live_tensors"]
opaque get_live_tensors : IO UInt64

@[extern "lean_torch_manual_seed"]
opaque manualSeed (seed : UInt64) : IO Unit
```

Makefile targets: `all` (default) and `dylib` (both build `libTyrC`), `soxr`,
`clean`. `check-deps` runs first and fails early, pointing at `deps/fetch.sh`,
when `external/git/soxr`, `external/wheels/torch` or the Arrow libraries are
missing.

## Usage example

This example uses indexed operations; native handles remain inside the adapters.
The checkpoint function checks stored shape and dtype before returning.

```lean
import Tyr.Core.Torch
import Tyr.Core.Typed.Neural
import Tyr.Lib.Checkpoint.Plan
open Tyr

def nativeExample : IO Unit := do
  let x : Tensor { shape := #[2, 2], dtype := .Float32, device := .CPU } := Tensor.ones #[2, 2]
  let y := Tensor.add x x
  let z ← Tensor.randn #[2, 2]
  IO.println s!"values: {← y.toFloatArray}, random shape: {z.runtimeShape}"
  IO.println s!"live tensors: {← Tyr.get_live_tensors}"

def loadCheckedWeight (path : System.FilePath) : IO (Tensor { shape := #[768, 768], dtype := .Float32, device := .CPU }) := do
  let src ← safetensors.Source.open path
  src.loadAs "layer.weight" ⟨#[768, 768], .Float32⟩
```

`Tests.FfiCrashProbe` is a separate intentional device-error probe. It is not a
normal unit test. Distributed examples require their own process-group setup;
see [distributed training](distributed.md).

Build and run through Lake:

```bash
lake build                                  # target libtyr → FFI header → make -C cc dylib
lake exe TrainGPT --device cpu              # build if needed, then run
# CUDA build for a specific GPU target:
lake -R -Kcuda=/usr/local/cuda -Kgpu=H100 build
# Probes of the fatal failure paths (libtorch | admission | admission-ok):
lake exe ffi_crash_probe admission
```

## Related guides

- [Getting started](getting-started.md) — the day-one build path this chapter explains
- [Core tensors](core/tensors.md) — the indexed tensor API and native adapter boundary
- [Autodiff](autodiff.md) — gradient bindings (`lean_torch_backward_loss` and friends)
- [Serialization](serialization.md) — safetensors handles and sharded loading
- [Distributed training](distributed.md) — the `Tyr.Distributed` collectives over c10d
- [Data loading](data.md) — parquet readers and other data-path bindings
- [Examples and testing](examples-and-testing.md) — the executables these link args serve

Exhaustive symbol-level documentation is generated separately by doc-gen4; see
`docbuild/`.
