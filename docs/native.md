# The native side

This chapter is for someone who writes or changes a C++ function that Lean calls. It follows one call across the boundary: what arrives, what the function does with it, what can go wrong, and what is left behind when the call returns.

## A call across the boundary

A Lean declaration bound to native code is implemented by one C function, an *export*. Lean passes its arguments in the C representation of their Lean types, the export calls libtorch, and it returns a value in the representation of the Lean result type.

The result type decides how the export reports a failure. There are three kinds, and the rest of this chapter refers to them by these names.

| Kind | Lean result type | A failure is |
| --- | --- | --- |
| pure | a plain value | an abort of the process |
| checked | `Except` | an error value, for failures that depend on the data |
| effectful | `IO` | an `IO` error, for failures of what lies outside the program and failures that depend on the data |

A pure export has no channel for an error, so anything it cannot do ends the process. This is deliberate: the Lean types are supposed to exclude every failure of a pure operation, and a failure that happens anyway means the types and the implementation disagree, or that libtorch has no kernel for a call the types allow.

## Arguments

### Natural numbers

Lean passes sizes, axes, indices and counts as `Nat`, which has no upper bound. C++ needs `int64_t`, `int` or something narrower, so every `Nat` is narrowed, and every narrowing is checked against the type it narrows to.

A `Nat` arrives as a `lean_object*`. Small values are stored in the pointer itself (a *scalar*); a value above `LEAN_MAX_SMALL_NAT` is a heap-allocated big number. On a 64-bit target `LEAN_MAX_SMALL_NAT` is `SIZE_MAX >> 1`, which is exactly `INT64_MAX`. So the question "does this fit `int64_t`" is the single test `lean_is_scalar`. The same fact makes the way back safe: a libtorch size is at most `INT64_MAX`, so it can be boxed with `lean_box` and returned as a `Nat`.

Three helpers do the narrowing:

- `natTo<T>(object, name)` returns the value if it is a scalar and no larger than the maximum of `T`. Otherwise it throws, naming the argument and the limit.
- `outsideNatTo<T>(object, name)` is `natTo<T>` for a `Nat` that reaches an effectful export unchecked, such as a device ordinal or a rank taken from the environment. A value that does not fit is an outside failure instead of an abort.
- `productTo<T>(a, b, name)` multiplies with an overflow check and compares the product with the maximum of `T`. It is for a size that C++ derives from several Lean values, such as a token count times a number of experts.
- `getShape(array)` turns an `Array Nat` into a vector of `int64_t` and throws if an element is not a scalar.

Some properties of these helpers are easy to miss.

`natTo<T>` returns `uint64_t`, not `T`. The type parameter only names the limit; the cast to the real type is a separate `static_cast` where the value is used. `T` must therefore be the type of that cast: `int` where a library takes `int`, `uint16_t` for a port, `uint32_t` for a sample rate. Writing `natTo<int64_t>` and then casting to `int` checks the wrong limit.

`natTo<uint64_t>` does not admit the whole range of `uint64_t`. Big numbers are rejected before the comparison, so the real limit is `LEAN_MAX_SMALL_NAT`.

`natTo` checks that a value is representable and nothing more. A bound against a tensor, such as `dim < rank` or `start + length ≤ size`, is a separate check. It has to be written so that it cannot wrap: `start ≤ size` and `length ≤ size - start`, never `start + length ≤ size`.

Calling `lean_unbox` on a big number reads a pointer as if it were a value. Nothing in the Lean runtime prevents it, so a `Nat` is unboxed only after the scalar test.

### Other values

A `UInt64` is an ordinary `uint64_t` parameter. Inside an array it is boxed and read with `lean_unbox_uint64`.

A dtype crosses as the `uint8_t` tag of its Lean constructor. `scalarTypeOfLeanDType` converts the tag to libtorch's dtype and throws on a tag it does not know. The table behind it has one row per Lean constructor, in Lean's order, and compile-time assertions keep it that way.

A device crosses as its Lean constructor: a tag, and for CUDA an ordinal, which is a `Nat` and is narrowed like any other. `getDevice` converts it.

A floating-point scalar that accompanies a tensor (a fill value, a clamp bound, an exponent) is a `double`. libtorch's own conversion to the tensor's dtype throws on a value outside the dtype's range, so the export converts the scalar itself before the call, once per call.

An `Option` is a scalar for `none` and a constructor with the value in field 0 for `some`. The two are told apart with `lean_is_scalar`. Where libtorch wants a sentinel such as `-1` for "none", the export produces it from `none`; the sentinel never comes from Lean.

### Numbers that stand for native objects

A few native objects cross the boundary as a `uint64_t`. On the Lean side each is a structure with a private constructor around that number, so Lean code can only pass back a number an export gave it. It can still pass one back after its object is gone.

A *work handle* names an asynchronous collective operation of distributed training. Ids come from a counter that starts at 1; `0` means the operation already completed synchronously. An id is looked up in a table, and one that is not there, such as a handle already waited on, is an `IO` error.

A *CUDA event* and a *CUDA stream* are the bits of the corresponding CUDA pointers. Nothing checks them: the number is cast to a pointer and handed to the CUDA runtime. An event that is never destroyed leaks, and a destroyed one is undefined behavior inside CUDA. The stream is the device's current stream and is not owned by Lean; asking for it when CUDA is unavailable is an `IO` error.

## Tensors

A tensor in Lean is an external object whose payload is a pointer to libtorch's tensor implementation. The Lean object owns one reference to it. When Lean frees the object, the finalizer `deleteTorchTensorFinalize` drops that reference.

An export receives a tensor either *borrowed* or *owned*. A borrowed argument still belongs to the caller, and the export must not release it. An owned argument belongs to the export, which must release it on every path out. Both have the same C type, so the compiler cannot see a mistake. Releasing a borrowed argument frees an object Lean is still using. Not releasing an owned one leaks it.

Three functions move a tensor across the boundary:

- `borrowTensor(object)` takes one more reference and returns a C++ tensor that drops it at the end of its scope. The Lean object is untouched. This is the normal way to read an argument.
- `giveTensor(tensor)` wraps a C++ tensor into a new Lean object that owns one reference. This is the normal way to return a result.
- `takeTensor(object)` consumes an owned argument. It acquires the C++ reference first and then releases the Lean one, so that afterwards the C++ tensor may be the only owner. Updates in place depend on this.

An owned argument of any kind, not only a tensor, goes into a scoped owner (`OwnedLeanObject` or `OwnedArg`) before the export does anything that can throw. The owner releases it on every path, including an exception from a narrowing or from libtorch.

`borrowTensor` checks that the object is an external object. That the external object is a tensor and not something else is checked in debug builds only.

Lean reads a tensor's shape, dtype and device from libtorch's metadata, which costs no copy and no device synchronization. After every operation Lean compares that metadata with the type it declared for the result. Native code takes no part in this comparison; it only returns the handle.

## Writing in place

Lean values are immutable, so an export that updates a tensor returns the updated tensor. If nothing else can observe the destination's memory, the export writes into it. Otherwise it writes into a copy. The caller gets the same result either way; only the cost differs, and for a KV cache the difference is a copy of the whole cache per generated token.

The decision is made by `canReuseTensorValue`, which allows a write in place only when all of the following hold:

- the device is CPU or CUDA;
- the tensor is strided and contiguous, starts at storage offset zero, and is not quantized, nested, conjugated or negated;
- the C++ tensor is the only owner of the tensor object;
- the tensor has no autograd state, is not an inference tensor, and shares its version counter with nothing;
- the storage is resizable, comes from libtorch's registered allocator for the device, and has exactly the tensor's size in bytes;
- the tensor object is the only owner of the storage, weak references included.

The third condition can hold only if the export took the destination as owned and released the Lean reference, which is what `takeTensor` does. A borrowed destination is always copied.

`tensorForValueUpdate` applies the decision: it returns the tensor itself or a clone. Before the write, `checkCopyMetadata` (for a whole tensor) or `checkSliceCopy` (for a slice along one axis) compares the destination with the source.

A reference count says who holds a buffer. It does not say who is still reading it. Two cases need their own argument.

On CUDA a kernel is queued when its call returns, not finished. A write in place is still safe, because every earlier reader is ordered before it: all work is queued on the device's current stream, and native code creates no streams of its own.

An asynchronous collective operation reads and writes its tensors in the background until it is waited on. Reference counts would not show that, so the pending operation is stored together with its tensors. That makes them non-unique, and an update made before the wait copies them.

## Counters

A copy that should have been a write in place changes no result, and neither does a handle that is never freed. Counters make such things visible. A counter is a process-wide number that native code increments and Lean reads through an effectful export.

| Counter | Variable | Read through | Counts |
| --- | --- | --- | --- |
| live handles | `g_live_lean_tensors` | `lean_torch_get_live_tensors` | tensor objects Lean owns at this moment |
| update copies | `g_value_update_copies` | `lean_torch_value_update_copies` | updates that copied their destination |
| update copy bytes | `g_value_update_copy_bytes` | `lean_torch_value_update_copy_bytes` | bytes those copies took |

The live-handle counter goes up when a tensor is given to Lean and down in the finalizer. If it grows without bound, tensors leak. It counts handles, not storages and not bytes, so two handles that share one storage count twice. It does not see other Lean objects an export failed to release, such as a shape array.

The two copy counters only grow, and both are incremented in one place, `countValueUpdateCopy`. Code written to update in place, such as decoding with a KV cache, should leave them unchanged. An increase means one of the conditions of the previous section failed, most often because some reference to the destination survived.

A new counter follows the copy counters:

- It is a lock-free atomic integer, incremented with relaxed ordering, so that it costs nothing next to the work it counts.
- A total is never reset. A reader takes two readings and subtracts. A reset would let one measured region corrupt another.
- Each number has its own export. Related numbers are combined on the Lean side.
- When time is measured next to a counter on CUDA, the device is synchronized before each reading. Otherwise work queued in one region is attributed to the next.
- A counter that is expected to stay at zero gets a test that requires zero, because nothing else would notice.

## Checks

Most exports pass their arguments straight to libtorch, which rejects a bad shape, dtype or device by throwing. Tyr adds its own check where libtorch would not throw, would throw too late, or would return something that has no meaning.

**Narrowing.** Every `Nat` is checked against the type it becomes, as described above.

**Values that fail asynchronously on the device.** An out-of-range index or class label on CUDA does not throw. It trips a device-side assertion in the kernel, and the next synchronization aborts; after that the CUDA context is unusable. On the CPU libtorch throws before indexing. Cross-entropy targets get one check of Tyr's own, on the device and without reading anything back: libtorch skips the target -100 instead of failing.

**Results that are wrong without an error.** The matrix logarithm is computed through an eigendecomposition. For a defective matrix, such as a Jordan block, that method can return the zero matrix and report nothing. A finite result is therefore not accepted as a logarithm. For a finite input the export checks, in order, that the imaginary part of the result is at most `1e-6`; that the real result is finite; and that the exponential of the result reproduces the input, with the residual scaled by the input's largest magnitude and a tolerance of `64 · n · ε` for the dtype.

**Non-finite values.** Elementwise and matrix kernels propagate NaN on their own. A factorization does not: given NaN it fails to converge and libtorch throws, so the export produces the NaN result itself. The matrix logarithm already reads its input once and returns NaN there when the input is not finite. The singular-value exports look at the input only after libtorch has reported a failure, so the ordinary path makes no extra pass; a failure on a finite input stays a failure.

**Failures reported as a status.** Matrix inversion uses libtorch's variant that returns a status and turns a nonzero status into a failure.

**Arguments libtorch would accept by convention.** Attention requires query, key and value of rank 4 with one dtype on one device, a mask on that device, and a finite dropout probability in `[0, 1]`. Index selection requires vector indices of an integer dtype on the data's device.

**A shape passed next to a tensor** is compared with the tensor's real shape.

A check that reads a value back from the device waits for the device. That cost is accepted only where the alternative is an asynchronous assertion or a wrong result.

A check is never removed because the Lean types already guarantee what it tests. If it looks redundant, that is said, and the check stays: it is the only thing that notices when the types and the implementation have drifted apart.

## Failures

A failed check is a C++ exception. What it becomes depends on the kind of the check and the kind of the export.

Three macros throw, one per kind of check.

| Macro | The check fails when | Pure export | Checked export | Effectful export |
| --- | --- | --- | --- | --- |
| `TYR_CONTRACT` | a fact the Lean types establish does not hold, or tyr or the machine is broken | abort | abort | abort |
| `TYR_VALUE` | the values of a well-typed input cannot be handled: a singular matrix, a matrix with no real logarithm | abort | error value | `IO` error |
| `TYR_OUTSIDE` | something reaches the export unchecked: a file, the network, a device, another process, state no Lean type carries | abort | abort | `IO` error |

`TYR_CONTRACT_ON_DEVICE` is `TYR_CONTRACT` for a condition held in a device tensor. It is checked on the device without a host read; on CUDA the abort comes at the next synchronization.

An exception that is none of these aborts in every export: a libtorch error, a missing kernel, exhausted memory, a failed narrowing.

A pure export has no wrapper. The exception reaches Tyr's terminate handler, which prints `[tyr] fatal: uncaught libtorch error at the Lean FFI boundary:` and the message, then aborts. With `TYR_VERBOSE_ERRORS` set it prints libtorch's full report instead of the short message.

A checked export wraps the same function as its pure counterpart in `tryCall`, so both make the same checks. `tryCall` turns two kinds of exception into an error value: a value failure and libtorch's linear-algebra error.

An effectful export that can fail in one of these two ways wraps its body in `ioCall`, which turns an outside failure and a value failure into an `IO` error of the form `context: message`. Every allocation, narrowing and libtorch call of the export goes inside the wrapper. An effectful export that cannot, such as a random factory or a counter, has no wrapper and returns its `IO` result directly: like a pure export, anything it cannot do aborts.

Which macro a check in an effectful export uses follows from the typed Lean operation above it. A fact that operation's type carries, such as a probability in `[0, 1]` or a positive sample rate, is `TYR_CONTRACT`. A fact no type carries is `TYR_OUTSIDE`: the contents of a file, an initialized process group, a tensor that still has its autograd graph.

A library reports some of these facts by throwing its own exception. The call is then wrapped in `refusalAs<Failure>`, which rethrows the library's refusal as the named kind: the autograd engine and the process group as outside failures, multinomial sampling as a value failure. A missing kernel and exhausted memory pass through it unchanged and abort.

A `Nat` that no type bounds, such as a device ordinal or a rank, is narrowed with `outsideNatTo` instead of `natTo`, so that a value too large for the native type is an outside failure instead of an abort.

Error strings are built with Lean's allocator, so reporting an exception makes no further C++ allocation.

### Calling back into Lean

One export, `lean_torch_functional_grad`, calls a Lean closure from C++. It turns autograd on for the duration, copies each input into a fresh autograd leaf, calls the closure on the leaves, and returns detached copies of the gradients. The leaves do not outlive the call.

The closure runs code generated by Lean, and that code releases its references with explicit calls on a normal return. It has no cleanup that runs when a C++ exception unwinds through it. An exception thrown by a pure operation inside the closure is therefore deliberately not turned into an error: unwinding would skip the releases. `applyPureAutogradCallback` catches every exception at the call, prints a message and aborts.

This applies only to exceptions from inside the closure. The check that the closure returned exactly one element runs after it has returned, and throws like any other check.

## State between calls

An export is not a function of its arguments alone. Native code keeps the following between calls, and none of it appears in a Lean type.

| State | Scope | Holds | Set by | Cleared by |
| --- | --- | --- | --- | --- |
| the three counters | process | see Counters | every handle given to Lean, every copying update | never |
| terminate handler | process | Tyr's handler and the one it replaced | loading the library | never |
| `g_process_group`, `g_store`, `g_rank`, `g_world_size`, `g_initialized` | process | the one distributed process group and its rendezvous store | initializing the group; a second initialization is an `IO` error | destroying the group |
| `g_pending_work`, `g_next_work_id` | process | every unfinished asynchronous collective, with its tensors | starting an asynchronous collective | waiting on it; destroying the group |
| `nativeScaleCache` | thread | for the NVFP4 MoE kernel: every scale tensor it has seen and a repacked copy of it | the first use of a scale tensor on the 4-bit path | never |
| `nativeGemmCache` | thread | for the same kernel: a cuBLASLt plan per device and matrix sizes | the first use of those sizes | never |
| audio input and output | process, Apple only | the open microphone queue, captured samples, a playing flag | starting input or playback | stopping input, end of playback |

All distributed state is guarded by one mutex, `g_dist_mutex`, and waiting on a collective holds it for the whole wait. A blocking wait therefore blocks every other distributed call. Polling a work id does not release it; only waiting does, and it releases the id even when the wait fails. Destroying the process group first waits on every pending operation, then clears everything, and only then reports the first failure.

The two kernel caches never evict. A scale tensor seen once stays allocated, with its repacked copy, for the life of the thread. Both caches are per thread, so another thread repacks and replans.

A tensor held by any of this state has an owner Lean does not know about. Every update of it copies, it is not freed when Lean drops its handle, and the live-handle counter does not show it.

Some state belongs to libtorch, and exports read or change it:

- **Random generators.** Random factories and dropout draw from them. Seeding sets the default CPU generator only; CUDA generators keep their state.
- **Autograd mode**, per thread. Exports change it only through a scoped guard that ends with the call: off for gradient snapshots, for zeroing gradients and for value updates; on for the callback export.
- **A tensor's gradient and `requires_grad` flag.** Backward, zeroing gradients and setting the flag change them.
- **The current CUDA stream**, on which every kernel is queued.

Two environment variables are read at run time. `TYR_VERBOSE_ERRORS` and `TYR_DEBUG_MPS` change only what is printed to stderr.
