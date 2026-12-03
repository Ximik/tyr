# Distributed training and orchestration

Tyr's distributed stack covers four layers: raw c10d collectives (`Tyr.Lib.Distributed`),
type-level shard arithmetic (`Tyr.Lib.Distributed.Sharding`), staged pipeline orchestration with
checkpoint/resume (`Tyr.Lib.Train.Pipeline`) with a JSONL run ledger
(`Tyr.Lib.Train.RunLedger`), and the policy-gradient pieces of group-relative
RL (`Tyr.Lib.Train.GRPO`). Use it when one GPU is not enough — data-parallel
training with averaged gradients is the well-trodden path — or when you want a
resumable, multi-stage training run with structured artifacts. The NanoChat
training and evaluation executables (`Examples/NanoChat/`) launch through
`Pipeline.withTorchrun` and use the collectives; `ChatRL` uses `GRPO`.

## Architecture and main abstractions

```
         Tyr.Lib.Train.RunLedger                    -- config.json / metrics.jsonl / checkpoints.jsonl
         Tyr.Lib.Train.Pipeline                           -- PipelineM: stages, retry, resume, report
Tyr.Lib.Distributed.Sharding       Tyr.Lib.Distributed              -- ShardedTensor over collectives
                   cc/src/tyr_distributed.cpp   -- c10d: NCCL / Gloo / TCPStore
```

The layers compose bottom-up; each one is usable independently. All Lean
modules are re-exported from the umbrella `Tyr.lean` (`Tyr.lean`) and
live in `torch.*` namespaces. The C++ side is a single global
`c10d::ProcessGroup` plus a `TCPStore` in `cc/src/tyr_distributed.cpp`; NCCL
is compile-time gated (`USE_C10D_NCCL`) and Gloo is always built. `deps/fetch.sh`
fetches the Gloo headers at the exact submodule revision used by the pinned
PyTorch wheel, and the native build stops if they are missing. Custom LibTorch
builds must also provide a compatible Gloo implementation. Async
work items live in a global map keyed by `UInt64` work ids.

### Collectives: `Tyr.Distributed` (`Tyr/Lib/Distributed.lean`)

Process-group lifecycle is explicit:

```lean
opaque initProcessGroup (backend masterAddr : @& String) (masterPort rank worldSize : UInt64) : IO Unit
opaque setCudaDevice (device : UInt64) : IO Unit
opaque getRank : IO UInt64
opaque getWorldSize : IO UInt64
opaque isInitialized : IO Bool
opaque destroyProcessGroup : IO Unit
opaque barrier : IO Unit
```

Collectives preserve input values and return independent results. Private native
collectives write only into fresh effectfully allocated buffers. `ReduceOp` is
`sum | avg | product | min | max`. An asynchronous reduction returns an awaiting
action; execute that action once to wait and obtain the completed tensor. A tensor
whose storage is still being written is never exposed to the caller. Native code
also holds the tensors of every pending operation until it is waited on, so an
in-place value update copies them instead of writing into them
([FFI and build](ffi-and-build.md#consuming-tensor-updates)).

```lean
def allReduce {σ : StaticSpec} (tensor : Tensor σ) (op : ReduceOp := .sum) : IO (Tensor σ)
def allReduceAsync {σ : StaticSpec} (tensor : Tensor σ) (op : ReduceOp := .sum) : IO (IO (Tensor σ))
def broadcast {σ : StaticSpec} (tensor : Tensor σ) (srcRank : UInt64) : IO (Tensor σ)
def reduceScatter {σ : StaticSpec} (worldSize : UInt64) (input : Tensor σ)
    (op : ReduceOp := .sum)
    : IO (Tensor (σ.withShape (σ.shape.set! 0 (σ.shape.getD 0 0 / worldSize))))
def allGather {σ : StaticSpec} (worldSize : UInt64) (input : Tensor σ)
    : IO (Tensor (σ.withShape (σ.shape.set! 0 (σ.shape.getD 0 0 * worldSize))))

structure WorkHandle where id : UInt64
def wait (handle : WorkHandle) : IO Unit
def waitAll (handles : Array WorkHandle) : IO Unit
```

For explicit work handles, `isCompleted` only observes successful completion. It
returns false while pending and reports failed work or an unknown handle as an
error. Polling retains the handle, including after an error, so `wait` or teardown
can drain it. Call `wait` after a successful poll to establish backend stream
synchronization and release the handle. Waiting consumes a handle even when the
operation fails or is aborted; a second wait is an error. `waitAll` attempts every
handle before reporting the first error.

For whole models, TensorStruct-aware helpers map the collective over every
leaf (`Tyr/Lib/Distributed.lean`) — the functions most loops call:

```lean
def broadcastParams [TensorStruct α] (params : α) : IO α          -- from rank 0
def allReduceGrads [TensorStruct α] (grads : α) (op := .avg) : IO α
def allReduceGradsAsync [TensorStruct α] (grads : α) (op := .avg) : IO (IO α)
```

The standard data-parallel recipe: `broadcastParams` once after init, local
forward/backward per rank, `allReduceGrads .avg` after backward, one
identical optimizer step on every rank using the returned gradient tree.
`Examples/NanoChat/Optim.lean` instead averages each gradient inside its
optimizer step and shards the optimizer state across ranks.

`tests/Tests/RunDistributedValues.lean` checks retained inputs and earlier outputs,
repeated list collectives, actual integer dtypes behind dynamic specifications,
trainability flags, and async completion on two CPU ranks:

```sh
deps/fetch.sh cpu
lake build --wfail RunDistributedValues
lake env python3 tests/suites/lean/test_distributed_values.py
```

Use `deps/fetch.sh cuda` instead when the checkout has a CUDA configuration.
The runner selects a localhost rendezvous port, starts both ranks, and terminates
and reaps its remaining processes if either rank fails or the 60-second deadline
expires. Per-rank logs and `report.json` go to `output/ci/distributed`; `--log-dir`,
`--timeout`, and `--port` can override these defaults. CPU CI runs this numerical
check on Linux and macOS. It qualifies Gloo CPU collectives, not multi-GPU NCCL
behavior.

`dist.withDistributed` brackets init/action/teardown for a single process group.
After successful initialization it runs teardown even if the action fails,
preserving the action's error when cleanup also fails. Teardown drains every
pending work item and resets process-group state before reporting its first
failure. Invalid initialization arguments fail before rendezvous, and process-group
state is published only after native construction succeeds. A
`DistributedSampler` (`Tyr/Lib/Distributed.lean`) shards a dataset
deterministically per rank with an LCG-seeded Fisher–Yates shuffle; the
examples currently shard data ad hoc instead.

`Tyr/Lib/Distributed.lean` also hosts the Polar Express / Muon FFI kernels
(`polarExpress`, `muonOrthogonalize`, `newtonSchulzStep`, `cautiousUpdate`,
native declarations in `Tyr/Core/FFI/Distributed.lean`) — orthogonalization math, not communication;
see [Optimization](optimization.md).

### Sharding: `Tyr.Distributed.Sharding` (`Tyr/Lib/Distributed/Sharding.lean`)

`shardSize` and `shardOffset` give one shard's size and start when a dimension
of `fullSize` is split across `numShards` ranks; the first
`fullSize % numShards` shards take one extra element.

Sharding is expressed at the type level: `shardedShape` projects a compile-time
`Shape` to this rank's shard shape, so a `ShardedTensor`'s local data has a
statically known size.

```lean
inductive ShardDim where first | last | dim (n : Nat)
structure ShardSpec where shardDim : ShardDim := .first; numShards shardIdx : UInt64

def shardSize   (fullSize numShards shardIdx : UInt64) : UInt64   -- first `remainder` shards get +1
def shardOffset (fullSize numShards shardIdx : UInt64) : UInt64
def shardedShape (s : Shape) (spec : ShardSpec) : Shape

abbrev ValidShard (rank worldSize : UInt64) := rank < worldSize

structure ShardedTensor (σ : StaticSpec) (rank worldSize : UInt64)
    (shardDim : ShardDim := .first) where
  shard : Tensor (σ.withShape (shardedShape σ.shape ⟨shardDim, worldSize, rank⟩))
  cachedFull : Option (Tensor σ) := none
  cacheIsStale : Bool := true
```

Operations retain the full tensor's dtype and concrete device:

- `ShardedTensor.fromFull full proof shardDim` slices a `Tensor σ` and checks
  the local shard metadata. The proof establishes `rank < worldSize`.
- `sharded.gather` returns `IO (Tensor σ × ShardedTensor σ rank worldSize sd)`
  and caches the gathered value. A fresh collective requires equal-sized shards.
- `sharded.scatterGrad fullGrad` reduces/scatters a `Tensor σ` and checks the
  result against `σ.withShape (shardedShape σ.shape ⟨sd, worldSize, rank⟩)`.
- `sharded.updateShard newShard` accepts that same indexed local specification
  and marks the cache stale.

This is the ZeRO pattern: keep one shard of each parameter (and optimizer
state) per rank, `gather` lazily for the forward pass, `scatterGrad` the
gradients back after backward. `MaybeSharded` (`Tyr/Lib/Distributed/Sharding.lean`) models
a parameter that is either sharded or replicated, with `updateWithGrad`
choosing all-reduce vs reduce-scatter accordingly. No other module uses it;
`ShardedEmbedding` and `ShardedAdamState` here are sketches.

Caveats: `fromFull` and `gather` slice and reassemble along dimension 0
regardless of `shardDim` (`Tyr/Lib/Distributed/Sharding.lean`), so non-`.first`
shardings are not honored at runtime, and `shardedShape` silently returns the
unsharded shape for cases it does not handle (`Tyr/Lib/Distributed/Sharding.lean`).

### Orchestration: `Tyr.Train.Pipeline` (`Tyr/Lib/Train/Pipeline.lean`)

The pipeline monad sequences named stages with status tracking, optional retry, and disk checkpointing:

```lean
abbrev PipelineM := StateT PipelineState IO

structure PipelineConfig where
  baseDir : String := "~/.cache/tyr"
  numGpus : Nat := 1
  resumeFromCheckpoint : Bool := true
  retryPolicy : RetryPolicy := {}
  checkpointAfterStage : Bool := true
  failFast : Bool := true
  runId : String := ""
  -- plus wandbEnabled / wandbRun, currently unused
```

Stage API:

```lean
def stage (name : String) (action : PipelineM Unit) : PipelineM Unit
def recordMetrics (metrics : List (String × String)) : PipelineM Unit
def log (msg : String) : PipelineM Unit        -- master rank only
```

Each `stage` records a `StageInfo` (status `pending | running | completed |
failed error`, timestamps, metrics, retry count) and, on master, appends a
ledger event under scope `stage/<name>` (`Tyr/Lib/Train/Pipeline.lean`). With
`checkpointAfterStage`, stage results are written to
`<baseDir>/.pipeline_checkpoint.json` after every stage; on startup, completed
stages are skipped. Resume is refused when the saved `repr config` does not
match the current config (`Tyr/Lib/Train/Pipeline.lean`), so
`resumeFromCheckpoint := true` is safe against config drift. On clean
completion the checkpoint file is removed.

Entry points:

```lean
def runPipelineWithHandlers (config) (logHandlers : Log.Handlers := {}) (action) : IO α
def withTorchrun (action : Launch → IO α) : IO α
def withDistributedWithHandlers (config) (logHandlers := {}) (action) : IO α
```

`Pipeline.withTorchrun` (not to be confused with `dist.withDistributed`)
reads the torchrun environment — `WORLD_SIZE`, `RANK`, `LOCAL_RANK`,
`MASTER_ADDR`, `MASTER_PORT` — initializes NCCL only when `WORLD_SIZE > 1`,
passes the rank, local rank and world size to the action as a `Launch`, and
destroys the process group afterwards; `withDistributedWithHandlers` runs a
pipeline inside it (`Tyr/Lib/Train/Pipeline.lean`).
`acquireTrainingDevice kind localRank isDistributed`
(`Tyr/Lib/Train/Pipeline.lean`) acquires a device of `kind`; in a distributed
run `cuda` takes `LOCAL_RANK` as its ordinal and a nonzero ordinal is an error. Logging is silent unless you pass
`Log.Handlers` (`onInfo`/`onWarn`/`onError` callbacks, `Tyr/IO/Log.lean`).

There is a background-task API (`background`, `await`, `Tyr/Lib/Train/Pipeline.lean`). `spawnBackground`
(`Tyr/Lib/Train/Pipeline.lean`) starts the action immediately via `IO.asTask`
and defers the wait to `await`, so these tasks run concurrently. At the end,
`finalizePipeline` writes `report.md` via the `Report` accumulator
(`Tyr/Lib/Train/Pipeline.lean`).

### Run ledger: `Tyr.Train.RunLedger` (`Tyr/Lib/Train/RunLedger.lean`)

A Tinker-style artifact layout shared by the recipe loops —
`<baseDir>/{config.json, metrics.jsonl, checkpoints.jsonl, checkpoints/, report.md}`:

```lean
structure RunArtifacts where baseDir; configPath; metricsPath; checkpointsPath; checkpointsDir; reportPath
def RunArtifacts.ofBaseDir (baseDir : String) : RunArtifacts

inductive ExistingRunPolicy where resume | overwrite | failIfExists
def prepare [Lean.ToJson α] (artifacts : RunArtifacts) (config : α) (policy := .resume) : IO Unit

def appendMetricEvent (artifacts) (event : MetricEvent) : IO Unit        -- one JSON line
def appendCheckpointEvent (artifacts) (event : CheckpointEvent) : IO Unit
```

`MetricEvent` carries a `scope`, optional `step`, and `MetricFields` built
with `metricStr` / `metricFloat` / `metricNat`;
a zero `timestampMs` is filled with `IO.monoMsNow`. Evaluator scheduling:

```lean
structure EvalSchedule where every : Nat := 0; runAtStart : Bool := false; runAtEnd : Bool := true
structure Evaluator (α : Type) where name : String; schedule : EvalSchedule; run : α → IO MetricFields
def runDueEvaluators (evaluators : Array (Evaluator α)) (ctx : α) (step : Nat) (isLastStep := false)
    : IO MetricFields   -- metrics prefixed with "<name>/"
```

### GRPO: `Tyr.Train.GRPO` (`Tyr/Lib/Train/GRPO.lean`)

On-policy policy gradient over groups of sampled completions, without a trust
region, importance weights or clipping:

```lean
def advantages {n : Nat} (rewards : Tensor ⟨#[n], .Float32, device⟩) : Tensor ⟨#[n], .Float32, device⟩
def loss {batch seq : Nat} (logProbs : Tensor ⟨#[batch, seq], .Float32, device⟩)
    (advantages : Tensor ⟨#[batch], .Float32, device⟩) (trained : Tensor ⟨#[batch, seq], .Bool, device⟩)
    (passes examples : PosNat) : Tensor ⟨#[], .Float32, device⟩
def passCounts (outcomes : Array (Array Bool)) (n : Nat) : Array Nat
```

`advantages` subtracts the group's mean reward; `loss` is the negated sum of
log-probability times advantage over the trained tokens, divided by their
count (at least one) and by the passes and examples accumulated into one
step; `passCounts` counts, for each `k`, the problems with a correct sample
among their first `k`.

## Key APIs

| Task | API | Where |
|---|---|---|
| Init/teardown a process group | `dist.initProcessGroup`, `dist.destroyProcessGroup`, `dist.setCudaDevice`, `dist.barrier` | `Tyr/Lib/Distributed.lean` |
| Rank/world queries | `dist.getRankAndWorldSize`, `dist.isInitialized` | `Tyr/Lib/Distributed.lean` |
| Sync parameters across ranks | `dist.broadcastParams` | `Tyr/Lib/Distributed.lean` |
| Average gradients across ranks | `dist.allReduceGrads grads .avg` | `Tyr/Lib/Distributed.lean` |
| Raw collectives | `dist.allReduce`, `dist.broadcast`, `dist.reduceScatter`, `dist.allGather` (+ `*Async`, `WorkHandle`) | `Tyr/Lib/Distributed.lean` |
| Shard size and offset | `Sharding.shardSize`, `Sharding.shardOffset` | `Tyr/Lib/Distributed/Sharding.lean` |
| Torchrun launch | `Pipeline.withTorchrun`, `acquireTrainingDevice` | `Tyr/Lib/Train/Pipeline.lean` |
| Run a staged pipeline | `Pipeline.withDistributedWithHandlers`, `stage`, `recordMetrics`, `log`, `PipelineConfig.resumeFromCheckpoint` | `Tyr/Lib/Train/Pipeline.lean` |
| Run artifacts | `RunLedger.RunArtifacts.ofBaseDir`, `prepare`, `appendMetricEvent`, `appendCheckpointEvent` | `Tyr/Lib/Train/RunLedger.lean` |
| Policy-gradient RL | `GRPO.advantages`, `GRPO.loss`, `GRPO.passCounts` | `Tyr/Lib/Train/GRPO.lean` |

## Usage example

The raw data-parallel pattern inside a torchrun launch:

```lean
Tyr.Train.Pipeline.withTorchrun fun launch => do
  let device ← Tyr.Train.Pipeline.acquireTrainingDevice kind launch.localRank (launch.worldSize > 1)
  let params ← Tyr.Distributed.broadcastParams params    -- identical starting point
  -- per step: local forward/backward, then
  let grads ← Tyr.Distributed.allReduceGrads (← TensorStruct.grads params) .avg
  -- ... identical optimizer step on every rank
```

A lighter-weight path for tests — no distributed init, no report — is
`initPipeline cfg` then `(do stage "a" ...; stage "b" ...).run initial` (`tests/Tests/TestPipeline.lean`).

## Running under torchrun

The binaries read torchrun's environment directly; launch them with
`torchrun --no_python` so env vars are set per process:

```bash
torchrun --standalone --nproc_per_node=8 --no_python \
  .lake/build/bin/TrainNanoChat --device-type cuda --depth=24
```

`scripts/nanochat/speedrun.sh` runs the NanoChat stages this way; see
[Getting started](getting-started.md#distributed-nanochat-scripts).

## Related guides

- [Getting started](getting-started.md) — the NanoChat speedrun script, build prerequisites.
- [Tensors](core/tensors.md) — `Tensor σ`, `Shape`, `Device`, the ops used by the collectives.
- [TensorStruct](core/tensorstruct.md) — the traversal that powers `broadcastParams` / `allReduceGrads`.
- [Optimization](optimization.md) — `Optim.adamw` / `AdamWState` used by both recipe loops, and the Polar Express kernels hosted in `Tyr/Lib/Distributed.lean`.
- [Data](data.md) — conversations and tasks.
- [Serialization](serialization.md) — checkpoint files referenced by `checkpoints.jsonl`.
- [Examples and testing](examples-and-testing.md) — the NanoChat executables and `tests/Tests/TestPipeline.lean` / `tests/Tests/TestRunLedger.lean`.

For exhaustive, per-symbol documentation of every definition in these modules,
see the doc-gen4 API reference generated from `docbuild/`.
