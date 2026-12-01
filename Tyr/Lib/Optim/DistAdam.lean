/-
  Tyr/Lib/Optim/DistAdam.lean

  Distributed Adam optimizer for embedding parameters.

  DistAdam is used in modded-nanogpt for:
  - Token embeddings
  - Value embeddings
  - Language model head
  - Scalar parameters

  Features:
  - Standard Adam with bias correction
  - Type-safe parameter sharding via ShardedTensor
  - Proper reduce-scatter/all-gather pattern
  - Per-parameter learning rate multipliers
  - Decoupled weight decay

  Based on modded-nanogpt's DistAdam implementation.
-/
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Distributed
import Tyr.Lib.Distributed.Sharding

namespace Tyr.Optim.DistAdam

open Tyr
open Tyr.Distributed.Sharding

/-- DistAdam configuration -/
structure Config where
  /-- Base learning rate -/
  lr : Float := 0.008
  /-- First moment decay (beta1) -/
  beta1 : Float := 0.65
  /-- Second moment decay (beta2) -/
  beta2 : Float := 0.95
  /-- Epsilon for numerical stability -/
  eps : Float := 1e-8
  /-- Weight decay (decoupled, AdamW-style) -/
  weightDecay : Float := 0.005
  /-- Whether to use distributed training -/
  distributed : Bool := false
  deriving Repr

/-- State for a single parameter in DistAdam -/
structure ParamState (σ : StaticSpec) where
  /-- First moment (mean of gradients) -/
  expAvg : Tensor σ
  /-- Second moment (mean of squared gradients) -/
  expAvgSq : Tensor σ
  /-- Step count for bias correction -/
  step : Nat := 0
  deriving Repr, TensorStruct

/-- Initialize parameter state with zeros -/
def initParamState {σ : StaticSpec} (param : Tensor σ) : ParamState σ := {
  expAvg := Tensor.zerosLike param
  expAvgSq := Tensor.zerosLike param
  step := 0
}

/-- One AdamW step, computed in Float32 whatever the parameter's dtype:
`p ← p * (1 - lr * wd)`, then the moments move toward `g` and `g²` by
`1 - beta1` and `1 - beta2`, and `p ← p - lr / (1 - beta1^t) * m / (sqrt (v / (1 - beta2^t)) + eps)`.
The parameter and the moments keep their dtype. -/
def update {s : Shape} {d : DType} {dev : Device} (cfg : Config) (lrMul wdMul : Float)
    (param grad : Tensor ⟨s, d, dev⟩) (state : ParamState ⟨s, d, dev⟩) :
    Tensor ⟨s, d, dev⟩ × ParamState ⟨s, d, dev⟩ :=
  let step := state.step + 1
  let lr := cfg.lr * lrMul
  let g := (Tensor.detach grad).toFloat32
  let p := Tensor.mulScalar (Tensor.detach param).toFloat32 (1.0 - lr * cfg.weightDecay * wdMul)
  let m := Tensor.lerp state.expAvg.toFloat32 g (1.0 - cfg.beta1)
  let v := Tensor.lerp state.expAvgSq.toFloat32 (g * g) (1.0 - cfg.beta2)
  let bias1 := 1.0 - cfg.beta1 ^ step.toFloat
  let bias2 := 1.0 - cfg.beta2 ^ step.toFloat
  let denom := Tensor.addScalar (Tensor.sqrt (Tensor.divScalar v bias2)) cfg.eps
  let p := p - Tensor.mulScalar (Tensor.div m denom) (lr / bias1)
  (Tensor.castDType p d, { step, expAvg := Tensor.castDType m d, expAvgSq := Tensor.castDType v d })

/-- `update`, with the new parameter a fresh trainable leaf. -/
def stepSingle {σ : StaticSpec} (param : Tensor σ) (grad : Tensor σ) (state : ParamState σ)
    (cfg : Config) (lrMul : Float := 1.0) (wdMul : Float := 1.0) : IO (Tensor σ × ParamState σ) := do
  let (p, state) := update cfg lrMul wdMul param grad state
  return (← Tensor.parameter p, state)

/-- Distributed Adam step with gradient aggregation.

    For distributed training:
    1. Reduce-scatter gradients across ranks
    2. Each rank updates its shard of parameters
    3. All-gather updated parameters

    This is more efficient than all-reduce as each rank only
    updates a portion of the parameters.
-/
private def canShardFirstDim (s : Shape) (worldSize : Nat) : Bool :=
  worldSize > 0 && s.size > 0 && s[0]! % worldSize == 0

private def firstDimShardShape (s : Shape) (worldSize : Nat) : Shape :=
  if s.size == 0 then
    s
  else
    #[s[0]! / worldSize] ++ s[1:].toArray

/-- Slice the leading axis of a tensor to `[start, start + len)`; the result is
    admitted at the caller's target shape. -/
private def sliceFirstDim {σ : StaticSpec} (t : Tensor σ) (start len : Nat)
    (shape' : Shape) : Tensor (σ.withShape shape') :=
  Tensor.ofRaw! (RawTensor.slice t.raw 0 start len)

def stepDistributed {σ : StaticSpec} [DType.RealFloating σ.dtype] (param : Tensor σ) (grad : Tensor σ) (state : ParamState σ)
    (cfg : Config) (lrMul : Float := 1.0) (wdMul : Float := 1.0) : IO (Tensor σ × ParamState σ) := do
  if !cfg.distributed then
    return (← stepSingle param grad state cfg lrMul wdMul)

  let isDist ← Distributed.isInitialized
  if !isDist then
    return (← stepSingle param grad state cfg lrMul wdMul)

  let worldSize ← Distributed.getWorldSize
  let rank ← Distributed.getRank
  if worldSize <= 1 then
    return (← stepSingle param grad state cfg lrMul wdMul)

  -- Match nanochat DistAdamW behavior where the first dimension must shard evenly.
  -- If not shardable, fall back to all-reduce + local step for compatibility.
  if !canShardFirstDim σ.shape worldSize then
    let gradReduced := Tensor.detach grad
    let gradReduced ← Distributed.allReduce gradReduced .avg
    return (← stepSingle param gradReduced state cfg lrMul wdMul)

  let firstDim := σ.shape[0]!
  let localRows := firstDim / worldSize
  let start := rank * localRows
  let localShape := firstDimShardShape σ.shape worldSize

  -- 1) materialize local parameter/state slices on the parameter device
  let paramLocal := sliceFirstDim param start localRows localShape
  let expAvgBase := state.expAvg
  let expAvgSqBase := state.expAvgSq
  let expAvgLocal := sliceFirstDim expAvgBase start localRows localShape
  let expAvgSqLocal := sliceFirstDim expAvgSqBase start localRows localShape

  -- 2) reduce-scatter averaged gradient shard
  let gradLocal := (← Distributed.reduceScatter worldSize grad .avg)
  let gradLocal : Tensor (σ.withShape localShape) ←
    pure (Tensor.ofRaw! gradLocal.raw)

  -- 3) local Adam update on shard
  let localState : ParamState (σ.withShape localShape) :=
    { step := state.step, expAvg := expAvgLocal, expAvgSq := expAvgSqLocal }
  let (newLocalParam, ⟨newExpAvg, newExpAvgSq, step⟩) :=
    update cfg lrMul wdMul paramLocal gradLocal localState

  -- 4) all-gather updated local shard and optimizer shards back to replicated form
  let gatherAs (label : String) (shard : Tensor (σ.withShape localShape)) : IO (Tensor σ) := do
    let gathered ← Distributed.allGather worldSize shard
    pure (Tensor.ofRaw! (σ := σ) gathered.raw)
  let gatheredParam ← gatherAs "parameter" newLocalParam
  let gatheredExpAvg ← gatherAs "first moment" newExpAvg
  let gatheredExpAvgSq ← gatherAs "second moment" newExpAvgSq

  let newParam ← Tensor.parameter (Tensor.detach gatheredParam)
  let newState : ParamState σ := {
    expAvg := gatheredExpAvg
    expAvgSq := gatheredExpAvgSq
    step := step
  }
  return (newParam, newState)

end Tyr.Optim.DistAdam
