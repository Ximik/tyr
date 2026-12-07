import Tyr.Core.TensorStruct
import Tyr.Core.Typed.Inplace
import Tyr.Core.FFI.ConstantSupport
import Tyr.Core.FFI.Distributed

/-!
# Tyr.Lib.Distributed

`Tyr.Lib.Distributed` provides Lean bindings and helpers for multi-process training.
It wraps core PyTorch distributed collectives and process-group lifecycle operations,
plus utilities for tensor-tree synchronization patterns.

## Major Components

- Process-group lifecycle (`initProcessGroup`, rank/world queries, barriers, teardown).
- Collective communication (`allReduce`, broadcast, reduce-scatter, all-gather, gather/scatter).
- Async operation handles (`WorkHandle`) and wait semantics.
- TensorStruct-aware helpers for synchronizing nested parameter/gradient structures.

## Scope

This module exposes communication primitives and synchronization building blocks.
Higher-level distributed training logic (optimizer/pipeline policies) should compose this layer.
-/

namespace Tyr.Distributed

open Tyr
open Tyr.Distributed.Native

/-- Handle for async distributed operations -/
structure WorkHandle where
  id : UInt64
  deriving Repr, BEq

def wait (handle : WorkHandle) : IO Unit :=
  waitImpl handle.id

/-! ## Collective Operations -/

/-- All-reduce into an independent result, preserving the input tensor and its
    `requiresGrad` flag. A trainable result is a new leaf. -/
def allReduce {σ : StaticSpec} (tensor : Tensor σ) (op : ReduceOp := .sum) : IO (Tensor σ) := do
  let requiresGrad := tensor.requiresGrad
  let result ← Data.cloneInferenceIO tensor
  let _ ← allReduceImpl result.raw op 0
  result.setRequiresGrad requiresGrad

/-- Launch all-reduce on an independent buffer. Execute the returned action once
    to await completion and obtain the result; no pending tensor is exposed. -/
def allReduceAsync {σ : StaticSpec} (tensor : Tensor σ) (op : ReduceOp := .sum) :
    IO (IO (Tensor σ)) := do
  let requiresGrad := tensor.requiresGrad
  let result ← Data.cloneInferenceIO tensor
  let id ← allReduceImpl result.raw op 1
  return do
    wait ⟨id⟩
    result.setRequiresGrad requiresGrad

/-- Return the tensor broadcast from `srcRank`, preserving the input value and
    its `requiresGrad` flag. A trainable result is a new leaf. -/
def broadcast {σ : StaticSpec} (tensor : Tensor σ) (srcRank : Nat) : IO (Tensor σ) := do
  let requiresGrad := tensor.requiresGrad
  let result ← Data.cloneInferenceIO tensor
  broadcastImpl result.raw srcRank
  result.setRequiresGrad requiresGrad

/-- Allocate private collective storage with the input's exact dtype and device. -/
private def collectiveOutput {σ : StaticSpec} (shape : Shape) (_input : Tensor σ) :
    IO (Tensor (σ.withShape shape)) := do
  let support ← σ.dtype.acquireConstantSupport σ.device
  let _ := support.down
  let template := Tensor.zerosFor { shape, dtype := σ.dtype, device := σ.device }
  let output ← Data.cloneInferenceIO template
  pure (Tensor.ofRaw! output.raw)

/-- Reduce-scatter (synchronous), return-allocated: the input's leading axis is
    chunked across `worldSize` ranks, so the result spec is computed from the
    input spec — no independent output shape can be claimed. -/
def reduceScatter {σ : StaticSpec} (worldSize : Nat) (input : Tensor σ)
    (op : ReduceOp := .sum)
    (_rank : 0 < σ.shape.size := by
      first | exact of_decide_eq_true rfl | omega | (simp <;> fail "a scalar has no leading axis"))
    : IO (Tensor (σ.withShape (σ.shape.setIfInBounds 0 (σ.shape.getD 0 0 / worldSize)))) := do
  let output ← collectiveOutput (σ.shape.setIfInBounds 0 (σ.shape.getD 0 0 / worldSize)) input
  let _ ← reduceScatterImpl output.raw input.raw op 0
  return output

/-- Reduce-scatter from per-rank inputs into an independent copy of `output`.
    All inputs and the output template retain their original values. -/
def reduceScatterList {σ : StaticSpec} (output : Tensor σ) (inputs : Array (Tensor σ))
    (op : ReduceOp := .sum) : IO (Tensor σ) := do
  let requiresGrad := output.requiresGrad
  let result ← Data.cloneInferenceIO output
  reduceScatterListImpl result.raw (inputs.map Tensor.toTensor) op
  result.setRequiresGrad requiresGrad

/-- All-gather (synchronous), return-allocated: the result concatenates the
    `worldSize` per-rank contributions along the leading axis, so its spec is
    computed from the input spec — no independent output shape can be claimed. -/
def allGather {σ : StaticSpec} (worldSize : Nat) (input : Tensor σ)
    (_rank : 0 < σ.shape.size := by
      first | exact of_decide_eq_true rfl | omega | (simp <;> fail "a scalar has no leading axis"))
    : IO (Tensor (σ.withShape (σ.shape.setIfInBounds 0 (σ.shape.getD 0 0 * worldSize)))) := do
  let output ← collectiveOutput (σ.shape.setIfInBounds 0 (σ.shape.getD 0 0 * worldSize)) input
  let _ ← allGatherImpl output.raw input.raw 0
  return output

/-- All-gather into independent copies of the output templates. Every returned
    entry has its own storage, including when templates share an input value. -/
def allGatherList {σ : StaticSpec} {k : Nat} (outputs : Vector (Tensor σ) k) (input : Tensor σ) :
    IO (Vector (Tensor σ) k) := do
  let results ← outputs.mapM Data.cloneInferenceIO
  allGatherListImpl (results.toArray.map Tensor.toTensor) input.raw
  (Vector.zipWith (fun result output => (result, output.requiresGrad)) results outputs).mapM
    fun (result, requiresGrad) => result.setRequiresGrad requiresGrad

/-! ## Async Operation Handling -/

/-- Wait for every async operation, then rethrow the first error if any wait
    failed. Later work handles are drained even when an earlier operation fails. -/
def waitAll (handles : Array WorkHandle) : IO Unit := do
  let mut firstError : Option IO.Error := none
  for h in handles do
    try
      wait h
    catch error =>
      if firstError.isNone then firstError := some error
  match firstError with
  | some error => throw error
  | none => pure ()

/-! ## Polar Express Operations -/

/-- `A @ Aᵀ` for an indexed matrix: the result shape is computed from the
    input, not claimed independently. -/
def xxt {m n : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (A : Tensor ⟨#[m, n], d, dev⟩) : IO (Tensor ⟨#[m, m], d, dev⟩) := do
  pure (Tensor.ofRaw! (← xxtImpl A.raw))

/-- `beta * A + alpha * (A @ Aᵀ)` for a matrix or a batch of matrices, spec-preserving.
    The native operation rejects non-square matrices. -/
def baPlusCaa {σ : StaticSpec} [DType.RealFloating σ.dtype] (A : Tensor σ) (alpha beta : Float)
    (_rank : σ.shape.size = 2 ∨ σ.shape.size = 3 := by first | exact Or.inl rfl | exact Or.inr rfl) :
    IO (Tensor σ) := do
  pure (Tensor.ofRaw! (← baPlusCaaImpl A.raw alpha beta))

/-- Single Newton-Schulz iteration step for a matrix or a batch of matrices, spec-preserving. -/
def newtonSchulzStep {σ : StaticSpec} [DType.RealFloating σ.dtype] (X : Tensor σ) (a b c : Float)
    (_rank : σ.shape.size = 2 ∨ σ.shape.size = 3 := by first | exact Or.inl rfl | exact Or.inr rfl) :
    IO (Tensor σ) := do
  pure (Tensor.ofRaw! (← newtonSchulzStepImpl X.raw a b c))

/-- Polar Express orthogonalization via Newton-Schulz iterations for a matrix
    or a batch of matrices, spec-preserving. -/
def polarExpress {σ : StaticSpec} [DType.RealFloating σ.dtype] (G : Tensor σ) (numIters : Nat := 5)
    (_rank : σ.shape.size = 2 ∨ σ.shape.size = 3 := by first | exact Or.inl rfl | exact Or.inr rfl) :
    IO (Tensor σ) := do
  pure (Tensor.ofRaw! (← polarExpressImpl G.raw numIters))

/-- Muon orthogonalization runs and returns BF16, including for Float32 inputs.
    Shape and placement are preserved; the output dtype is explicit. -/
def muonOrthogonalize {σ : StaticSpec} [DType.RealFloating σ.dtype] (G : Tensor σ) (numIters : Nat := 5)
    (_rank : 2 ≤ σ.shape.size := by simp) :
    IO (Tensor (σ.withDType .BFloat16)) := do
  pure (Tensor.ofRaw! (← muonOrthogonalizeImpl G.raw numIters))

/-- Cautious weight decay update, spec-preserving. -/
def cautiousUpdate {σ : StaticSpec} [DType.RealFloating σ.dtype] (param update : Tensor σ) (lr wd : Float) : IO (Tensor σ) := do
  pure (Tensor.ofRaw! (← cautiousUpdateImpl param.raw update.raw lr wd))

/-! ## Helper Functions -/

/-- Run a distributed computation and always clean up after a successful init.
    If both the action and cleanup fail, preserve the action error; after a
    successful action, report any cleanup error instead of returning its result. -/
def withDistributed (backend masterAddr : String) (masterPort rank worldSize : Nat)
    (action : IO α) : IO α := do
  initProcessGroup backend masterAddr masterPort rank worldSize
  let result ← action.toBaseIO
  let cleanup ← destroyProcessGroup.toBaseIO
  match result with
  | .error error => throw error
  | .ok value =>
    match cleanup with
    | .error error => throw error
    | .ok _ => pure value

/-- Get rank and world size as a pair -/
def getRankAndWorldSize : IO (Nat × Nat) := do
  let rank ← getRank
  let worldSize ← getWorldSize
  return (rank, worldSize)

/-- Broadcast model parameters from rank 0 to all processes -/
def broadcastParams {α : Type} [TensorStruct α] (params : α) : IO α := do
  TensorStruct.mapM (fun t => broadcast t 0) params

/-- All-reduce gradient values across all processes, preserving the input tree.

    Args:
    - grads: Gradient structure (typically from TensorStruct.grads)
    - op: Reduce operation (default: average across ranks)

    After this call, all ranks have the same averaged gradients.
-/
def allReduceGrads {α : Type} [TensorStruct α] (grads : α) (op : ReduceOp := .avg) : IO α := do
  TensorStruct.mapM (fun t => allReduce t op) grads

/-- Launch all gradient reductions, returning an action that waits for every
    operation before exposing the independent result tree. Execute it once.
-/
def allReduceGradsAsync {α : Type} [TensorStruct α] (grads : α) (op : ReduceOp := .avg)
    : IO (IO α) := do
  let handlesRef ← IO.mkRef #[]
  let flagsRef ← IO.mkRef #[]
  try
    let result ← TensorStruct.mapM (fun t => do
      flagsRef.modify (·.push t.requiresGrad)
      let output ← Data.cloneInferenceIO t
      let id ← allReduceImpl output.raw op 1
      handlesRef.modify (·.push (WorkHandle.mk id))
      pure output
    ) grads
    let handles ← handlesRef.get
    return do
      waitAll handles
      let flags ← flagsRef.get
      let restore : StateT Nat IO α := TensorStruct.mapM (fun output => do
        let index ← get
        set (index + 1)
        output.setRequiresGrad (flags[index]?.getD false)) result
      return (← restore.run 0).1
  catch error =>
    -- Drain any operations launched before a later leaf failed.
    for handle in (← handlesRef.get) do
      try wait handle catch _ => pure ()
    throw error

/-! ## Distributed Sampler -/

/-- Configuration for distributed data sampling.
    Ensures each rank gets a different portion of the dataset.
-/
structure DistributedSamplerConfig where
  /-- Total size of the dataset -/
  datasetSize : Nat
  /-- Rank of this process -/
  rank : Nat
  /-- Total number of processes -/
  worldSize : Nat
  /-- Random seed for shuffling -/
  seed : UInt64 := 42
  /-- Whether to shuffle indices -/
  shuffle : Bool := true
  /-- Whether to drop the last incomplete batch -/
  dropLast : Bool := false
  deriving Repr

/-- Distributed sampler for sharding data across ranks.

    Usage:
    ```lean
    let sampler := DistributedSampler.create cfg
    for idx in sampler.indices do
      let sample := dataset[idx]!
      -- process sample
    ```
-/
structure DistributedSampler where
  /-- Configuration -/
  config : DistributedSamplerConfig
  /-- Indices for this rank -/
  indices : Array Nat
  /-- Current epoch (for re-shuffling) -/
  epoch : Nat := 0
  deriving Repr

/-- LCG random number generator for deterministic shuffling -/
private def lcgNext (state : UInt64) : UInt64 :=
  state * 6364136223846793005 + 1442695040888963407

/-- Fisher-Yates shuffle -/
private def shuffleArray (arr : Array Nat) (seed : UInt64) : Array Nat := Id.run do
  if arr.size <= 1 then return arr
  let mut result : Vector Nat arr.size := ⟨arr, rfl⟩
  let mut state := seed
  for h : i in [:(arr.size - 1)] do
    state := lcgNext state
    have hi : i < arr.size - 1 := h.upper
    have hj := Nat.mod_lt state.toNat (show arr.size - i > 0 by omega)
    result := result.swap i (i + state.toNat % (arr.size - i)) (by omega) (by omega)
  return result.toArray

/-- Create a distributed sampler that shards data across ranks.

    Each rank gets datasetSize / worldSize indices, starting from
    rank * (datasetSize / worldSize).

    If shuffle is true, indices are shuffled deterministically
    using the seed (same shuffle on all ranks, different slices).
-/
def DistributedSampler.create (cfg : DistributedSamplerConfig) : DistributedSampler := Id.run do
  let totalSize := cfg.datasetSize
  let worldSize := cfg.worldSize
  let rank := cfg.rank

  -- Compute shard boundaries
  let samplesPerRank := totalSize / worldSize
  let remainder := totalSize % worldSize

  -- First 'remainder' ranks get one extra sample
  let startIdx := if rank < remainder then
      rank * (samplesPerRank + 1)
    else
      remainder * (samplesPerRank + 1) + (rank - remainder) * samplesPerRank

  let numSamples := if rank < remainder then samplesPerRank + 1 else samplesPerRank

  -- Generate all indices
  let allIndices := Array.range totalSize

  -- Shuffle if requested (same shuffle for all ranks)
  let allIndices := if cfg.shuffle then
      shuffleArray allIndices cfg.seed
    else
      allIndices

  -- Extract this rank's portion
  let indices := allIndices.extract startIdx (startIdx + numSamples)

  { config := cfg, indices := indices, epoch := 0 }

end Tyr.Distributed
