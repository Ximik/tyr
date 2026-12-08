/-
  Tyr/Lib/Optim/NorMuon.lean

  NorMuon Optimizer implementation for Tyr.

  NorMuon is an advanced optimizer combining:
  - Muon's orthogonalized momentum (via Polar Express)
  - Low-rank variance reduction (Adafactor-style)
  - Decoupled weight decay (AdamW-style: `p ← p - lr_eff * wd * p`)
  - Distributed training with reduce-scatter/all-gather

  Based on modded-nanogpt's NorMuon implementation.
-/
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive
import Tyr.Core.Typed.Neural
import Tyr.Lib.Distributed
import Tyr.Lib.Optim.PolarExpress
import Tyr.Core.TensorStruct.Indexed

namespace Tyr.Optim.NorMuon

open Tyr

/-- Parameter labels for grouping parameters with different update rules -/
inductive ParamLabel where
  | smearGate   : ParamLabel  -- Smear gate parameters
  | attnGate    : ParamLabel  -- Attention gate parameters
  | attn        : ParamLabel  -- Attention weight matrices
  | mlp         : ParamLabel  -- MLP weight matrices
  | embed       : ParamLabel  -- Token embeddings
  | lmHead      : ParamLabel  -- Language model head
  | scalars     : ParamLabel  -- Learnable scalar parameters
  | valueEmbed  : ParamLabel  -- Value embeddings
  deriving Repr, BEq, Hashable

/-- NorMuon configuration -/
structure Config where
  /-- Base learning rate -/
  lr : Float := 0.023
  /-- Weight decay (decoupled, AdamW-style; per-step decay is
      `effectiveLr * weightDecay * wdMul`, 0.0 disables) -/
  weightDecay : Float := 1.2
  /-- Momentum coefficient -/
  momentum : Float := 0.95
  /-- Second moment coefficient for variance reduction -/
  beta2 : Float := 0.95
  /-- Number of Newton-Schulz iterations for Polar Express -/
  numIters : Nat := 5
  /-- Whether to use distributed training -/
  distributed : Bool := false
  /-- World size for distributed (set automatically if distributed=true) -/
  worldSize : Nat := 1
  deriving Repr

/-- State for a single parameter in NorMuon -/
structure ParamState (σ : StaticSpec) where
  /-- Momentum buffer (EMA of orthogonalized gradients) -/
  momentumBuffer : Option (Tensor σ) := none
  /-- Second moment for variance reduction (scalar; mean of squared gradients) -/
  secondMoment : Option (Tensor σ.sumSpec) := none
  /-- Step count for bias correction -/
  step : Nat := 0
  deriving Repr, TensorStruct

/-- Initialize state for a parameter. -/
def initParamState {σ : StaticSpec} (_param : Tensor σ) : ParamState σ := {
  momentumBuffer := none
  secondMoment := none
  step := 0
}

/-- Update momentum buffer with orthogonalized gradient.

    Matches nanochat Muon:
    buf_t = momentum * buf_{t-1} + (1 - momentum) * g
-/
def updateMomentum {σ : StaticSpec} [DType.RealFloating σ.dtype] (orthGrad : Tensor σ)
    (momentumBuffer : Option (Tensor σ)) (momentum : Float) : Tensor σ :=
  match momentumBuffer with
  | some buf =>
    let decayed := Tensor.mulScalar buf momentum
    let scaled := Tensor.mulScalar orthGrad (1.0 - momentum)
    Tensor.add decayed scaled
  | none => Tensor.mulScalar orthGrad (1.0 - momentum)

/-- Compute aspect ratio scaling for a tensor shape.
    For 2D matrices: sqrt(max(1, height/width))
    For other tensors: 1.0

    This scales the learning rate for tall matrices (more rows than columns),
    following nanochat/modded-nanogpt's approach. -/
def aspectRatioScale (shape : Shape) : Float :=
  if h : shape.size >= 2 then
    let height := shape[shape.size - 2].toFloat
    let width := shape[shape.size - 1].toFloat
    if height > width then
      Float.sqrt (height / width)
    else
      1.0
  else
    1.0

/-- Single Muon-style update step for one parameter.

    Matches nanochat's Muon semantics:
    1. Orthogonalize gradient via Newton-Schulz
    2. Update momentum buffer
    3. Apply Nesterov-style blended update
    4. Apply aspect-ratio learning-rate scaling
    5. Apply decoupled weight decay (AdamW-style, matching DistAdam):
       `param ← param - effectiveLr * weightDecay * wdMul * param`
-/
def stepSingle {σ : StaticSpec} [DType.RealFloating σ.dtype] (param : Tensor σ) (grad : Tensor σ) (state : ParamState σ)
    (cfg : Config) (lrMul wdMul : Float)
    (hRank : 2 ≤ σ.shape.size := by simp) :
    IO (Tensor σ × ParamState σ) := do
  -- Match nanochat ordering:
  -- 1) momentum buffer update on raw gradients
  -- 2) Nesterov blend
  -- 3) orthogonalize blended update
  let gRaw := Tensor.detach grad
  let newMomentum := updateMomentum gRaw state.momentumBuffer cfg.momentum
  let nesterovGrad := Tensor.add (Tensor.mulScalar gRaw (1.0 - cfg.momentum))
    (Tensor.mulScalar newMomentum cfg.momentum)
  -- Zero gradients should stay zero; this avoids entering Newton-Schulz on
  -- exact zeros while preserving reference Muon semantics.
  let nesterovAbsMax :=
    if h : 0 < Shape.numel σ.shape then Tensor.item (Tensor.maxAll (Tensor.abs nesterovGrad) h) else 0.0
  let aspectScale := aspectRatioScale σ.shape
  let effectiveLr := cfg.lr * lrMul * aspectScale
  let wd := cfg.weightDecay * wdMul
  -- Apply weight decay (decoupled, AdamW-style), matching DistAdam.
  let paramDecayed := if wd > 0.0 then
      let decay := Tensor.mulScalar (Tensor.detach param) (effectiveLr * wd)
      Tensor.sub (Tensor.detach param) decay
    else
      Tensor.detach param
  let update ← if nesterovAbsMax == 0.0 then
      pure nesterovGrad
    else do
      let orthGrad ← PolarExpress.muonOrthogonalize nesterovGrad cfg.numIters hRank
      -- Match native Muon: scale in BF16, then restore the parameter dtype
      -- for subtraction. Never claim the BF16 kernel result has the input dtype.
      pure (Tensor.castLike param (Tensor.mulScalar (Tensor.detach orthGrad) effectiveLr))
  let newParam := Tensor.sub paramDecayed update
  let newParam ← Tensor.parameter (Tensor.detach newParam)

  let newState : ParamState σ := {
    momentumBuffer := some newMomentum
    secondMoment := none
    step := state.step + 1
  }

  return (newParam, newState)

/-- Distributed Muon step with owner-based updates.

    This mirrors nanochat DistMuon semantics:
    1. Average gradients across ranks.
    2. Only `ownerRank` computes the Muon update and advances state.
    3. Broadcast updated parameter (and momentum buffer) from owner.
-/
def stepDistributedOwner {σ : StaticSpec} [DType.RealFloating σ.dtype] (param : Tensor σ) (grad : Tensor σ)
    (state : ParamState σ)
    (cfg : Config) (lrMul wdMul : Float) (ownerRank : Nat)
    (hRank : 2 ≤ σ.shape.size := by simp) :
    IO (Tensor σ × ParamState σ) := do
  let isDist ← Distributed.isInitialized
  if !cfg.distributed || !isDist then
    return (← stepSingle param grad state cfg lrMul wdMul hRank)

  let worldSize ← Distributed.getWorldSize
  if worldSize <= 1 then
    return (← stepSingle param grad state cfg lrMul wdMul hRank)

  let rank ← Distributed.getRank
  let gradAvg := Tensor.detach grad
  let gradAvg ← Distributed.allReduce gradAvg .avg

  let (ownerParam, ownerState) ←
    if rank == ownerRank then
      stepSingle param gradAvg state cfg lrMul wdMul hRank
    else
      pure (param, state)

  let paramSynced := if rank == ownerRank then ownerParam else Tensor.detach param
  let paramSynced ← Distributed.broadcast paramSynced ownerRank

  let momentumSynced :=
    if rank == ownerRank then
      ownerState.momentumBuffer.getD (Tensor.zerosLike paramSynced)
    else
      Tensor.zerosLike paramSynced
  let momentumSynced ← Distributed.broadcast momentumSynced ownerRank

  let newParam ← Tensor.parameter (Tensor.detach paramSynced)
  let newState : ParamState σ := {
    momentumBuffer := some momentumSynced
    secondMoment := ownerState.secondMoment
    step := state.step + 1
  }
  return (newParam, newState)

/-- Local (non-distributed) Muon step for a homogeneous parameter group. -/
private def stepGroupLocal {σ : StaticSpec} [DType.RealFloating σ.dtype] {k : Nat}
    (params grads : Vector (Tensor σ) k)
    (states : Vector (ParamState σ) k)
    (cfg : Config) (lrMul wdMul : Float)
    (hRank : 2 ≤ σ.shape.size := by simp)
    : IO (Vector (Tensor σ) k × Vector (ParamState σ) k) := do
  let steps ← (Vector.finRange k).mapM fun i =>
    stepSingle params[i] grads[i] states[i] cfg lrMul wdMul hRank
  return (steps.map (·.1), steps.map (·.2))

/-- Distributed Muon step for a homogeneous parameter group.

    This matches nanochat DistMuon group semantics:
    - Parameters are processed in blocks of `worldSize`.
    - For each block, rank `r` owns parameter `base + r` (if it exists).
    - Gradients are averaged with `reduce_scatter` over explicit per-rank lists.
    - Updated owner parameters are replicated with `all_gather`.
-/
def stepDistributedGroup {σ : StaticSpec} [DType.RealFloating σ.dtype] {k : Nat}
    (params grads : Vector (Tensor σ) k)
    (states : Vector (ParamState σ) k)
    (cfg : Config) (lrMul wdMul : Float := 1.0)
    (hRank : 2 ≤ σ.shape.size := by simp)
    : IO (Vector (Tensor σ) k × Vector (ParamState σ) k) := do
  let some template := params[0]? | return (params, states)

  let isDist ← Distributed.isInitialized
  if !cfg.distributed || !isDist then
    return (← stepGroupLocal params grads states cfg lrMul wdMul hRank)

  let worldSize ← Distributed.getWorldSize
  if worldSize <= 1 then
    return (← stepGroupLocal params grads states cfg lrMul wdMul hRank)

  let rank ← Distributed.getRank
  let zeroBuf := Tensor.zerosLike template
  let mut outParams := params
  let mut outStates := states
  let mut base : Nat := 0

  while base < k do
    -- Build per-rank inputs for reduce-scatter (pad with zeros for short tails).
    let mut rsInputs : Array (Tensor σ) := #[]
    for j in [:worldSize] do
      let idx := base + j
      let g := grads[idx]?.getD zeroBuf
      rsInputs := rsInputs.push g

    let ownerIdx := base + rank
    let gradOwner := if h : ownerIdx < k then Tensor.zerosLike params[ownerIdx]
      else Tensor.zerosLike zeroBuf
    let gradOwner ← Distributed.reduceScatterList gradOwner rsInputs .avg

    let (ownerParam, ownerState) ←
      if h : ownerIdx < k then
        stepSingle params[ownerIdx] gradOwner states[ownerIdx] cfg lrMul wdMul hRank
      else
        pure (zeroBuf, initParamState zeroBuf)

    -- Gather updated owner parameters back to all ranks for this block.
    let mut gatherParams : Array (Tensor σ) := #[]
    for j in [:worldSize] do
      let idx := base + j
      let t := if h : idx < k then params[idx] else zeroBuf
      gatherParams := gatherParams.push (Tensor.detach t)
    gatherParams ← Distributed.allGatherList gatherParams ownerParam

    -- Gather owner momentum buffers to keep replicated checkpoint-compatible state.
    let mut gatherMomentum : Array (Tensor σ) := #[]
    for j in [:worldSize] do
      let idx := base + j
      let t := if h : idx < k then params[idx] else zeroBuf
      gatherMomentum := gatherMomentum.push (Tensor.zerosLike t)
    let agMomentum := ownerState.momentumBuffer.getD (Tensor.zerosLike ownerParam)
    gatherMomentum ← Distributed.allGatherList gatherMomentum agMomentum

    for j in [:worldSize] do
      let idx := base + j
      if h : idx < k then
        let some gatheredParam := gatherParams[j]? |
          throw (IO.userError "NorMuon.stepDistributedGroup: gathered parameter list is too short")
        let some gatheredMomentum := gatherMomentum[j]? |
          throw (IO.userError "NorMuon.stepDistributedGroup: gathered momentum list is too short")
        let pSynced ← Tensor.parameter (Tensor.detach gatheredParam)
        outParams := outParams.set idx pSynced h
        let prevState := outStates[idx]
        let stSynced : ParamState σ := {
          momentumBuffer := some (Tensor.detach gatheredMomentum)
          secondMoment := prevState.secondMoment
          step := prevState.step + 1
        }
        outStates := outStates.set idx stSynced h

    base := base + worldSize

  return (outParams, outStates)

/-- Step function for parameters using AdamW-like updates (non-orthogonalized).

    Used for embeddings, scalars, and other non-matrix parameters where
    orthogonalization doesn't apply.

    Note: weight decay here is coupled L2-style (`grad + wd * param`, so the
    decay is scaled by the learning rate through the momentum update), while
    `stepSingle` uses decoupled AdamW-style decay
    (`param ← param - effectiveLr * weightDecay * wdMul * param`). The two
    paths therefore apply `weightDecay` inconsistently; the coupled form also
    interacts with momentum, unlike true AdamW.
-/
def stepAdamLike {σ : StaticSpec} [DType.RealFloating σ.dtype] (param : Tensor σ) (grad : Tensor σ) (state : ParamState σ)
    (cfg : Config) (lrMul wdMul : Float) : IO (Tensor σ × ParamState σ) := do
  -- Simple SGD with momentum for non-matrix params
  let effectiveWd := cfg.weightDecay * wdMul
  let gradWithWd := if effectiveWd > 0 then
      Tensor.add grad (Tensor.mulScalar param effectiveWd)
    else
      grad

  -- Update momentum
  let newMomentum := updateMomentum gradWithWd state.momentumBuffer cfg.momentum

  -- Apply update
  let effectiveLr := cfg.lr * lrMul
  let update := Tensor.mulScalar newMomentum effectiveLr
  let newParam := Tensor.sub param update
  let newParam ← Tensor.parameter (Tensor.detach newParam)

  let newState : ParamState σ := {
    momentumBuffer := some newMomentum
    secondMoment := state.secondMoment
    step := state.step + 1
  }

  return (newParam, newState)

/-- Momentum schedule used by nanochat base/mid training.

    Warmup only:
    - Warmup: 300 steps (0.85 -> baseMomentum)
    - Then constant at baseMomentum
-/
def getMomentum (step totalSteps : Nat) (baseMomentum : Float := 0.95)
    (warmupSteps : Nat := 300) (cooldownSteps : Nat := 50) : Float :=
  let _ := totalSteps
  let _ := cooldownSteps
  let minMomentum := 0.85
  if step < warmupSteps then
    -- Linear warmup
    let progress := step.toFloat / warmupSteps.toFloat
    minMomentum + progress * (baseMomentum - minMomentum)
  else
    baseMomentum

/-! ## nanochat's Muon

The Muon step of nanochat's `MuonAdamW` for one Float32 matrix: Nesterov
momentum, `PolarExpress.orthogonalize`, Muon+ renormalization to the norm
`sqrt (min m n)`, variance reduction by a factored second moment, and
cautious weight decay. -/

structure Muon where
  lr : Float
  momentum : Float
  beta2 : Float
  weightDecay : Float
  nsSteps : Nat := 5
  deriving Repr

/-- The second moment of an `m × n` matrix: one value per row when `n ≤ m`,
one per column otherwise. -/
abbrev SecondMoment (m n : Nat) (dev : Device) :=
  Select (Tensor ⟨#[1, n], .Float32, dev⟩) (Tensor ⟨#[m, 1], .Float32, dev⟩) (decide (n ≤ m))

structure MatrixState (m n : Nat) (dev : Device) where
  momentum : Tensor ⟨#[m, n], .Float32, dev⟩
  second : SecondMoment m n dev
  deriving TensorStruct

def MatrixState.init {m n : Nat} {dev : Device} (p : Tensor ⟨#[m, n], .Float32, dev⟩) : MatrixState m n dev :=
  { momentum := Tensor.zerosLike p
    second := Id.run <| Select.build (decide (n ≤ m))
      (pure (Tensor.zeros #[1, n] (device := dev))) (pure (Tensor.zeros #[m, 1] (device := dev))) }

/-- Rescale `g` by the step size from the updated second moment, keeping the
norm the old second moment estimate gives `g`. `vMean` holds `g²` averaged
over `size` entries. -/
private def varianceScale {m n : Nat} {s : Shape} {dev : Device}
    (g : Tensor ⟨#[m, n], .Float32, dev⟩) (vMean second : Tensor ⟨s, .Float32, dev⟩)
    (size : Nat) (beta2 : Float) (h : Shape.BroadcastToCompatible s #[m, n])
    (h1 : Shape.BroadcastToCompatible #[] s := by broadcast_shape) :
    Tensor ⟨#[m, n], .Float32, dev⟩ × Tensor ⟨s, .Float32, dev⟩ :=
  let vNorm := Tensor.sqrt (Tensor.mulScalar (Tensor.sumAll vMean) size.toFloat)
  let second := Tensor.lerp second vMean (1.0 - beta2)
  let stepSize := Tensor.rsqrt (Tensor.clampMin second 1e-10)
  let vNormNew := Tensor.sqrt (Tensor.sumAll (Tensor.mulScalar vMean size.toFloat * (stepSize * stepSize)))
  let ratio : Tensor ⟨#[], .Float32, dev⟩ := Tensor.div vNorm (Tensor.clampMin vNormNew 1e-10)
  let finalScale := stepSize * ratio.broadcastTo s h1
  (g * finalScale.broadcastTo #[m, n] h, second)

/-- `varianceScale` over rows (`.ofTrue`) or columns (`.ofFalse`). -/
private def reduceVariance {m n : Nat} {dev : Device} {b : Bool} (g : Tensor ⟨#[m, n], .Float32, dev⟩) :
    Select (Tensor ⟨#[1, n], .Float32, dev⟩) (Tensor ⟨#[m, 1], .Float32, dev⟩) b → Float →
    Tensor ⟨#[m, n], .Float32, dev⟩ × Select (Tensor ⟨#[1, n], .Float32, dev⟩) (Tensor ⟨#[m, 1], .Float32, dev⟩) b
  | .ofTrue second, beta2 =>
    let vMean : Tensor ⟨#[m, 1], .Float32, dev⟩ := Tensor.meanDim (g * g) 1 true
    let (g, second) := varianceScale g vMean second n beta2 (by broadcast_shape)
    (g, .ofTrue second)
  | .ofFalse second, beta2 =>
    let vMean : Tensor ⟨#[1, n], .Float32, dev⟩ := Tensor.meanDim (g * g) 0 true
    let (g, second) := varianceScale g vMean second m beta2 (by broadcast_shape)
    (g, .ofFalse second)

/-- One step on `p` from gradient `g`; `bfloat16` runs the orthogonalization in
BFloat16. The learning rate is scaled by `sqrt (max 1 (m / n))`. -/
def matrixStep {m n : Nat} {dev : Device} (h : Muon) (bfloat16 : Bool)
    (p g : Tensor ⟨#[m, n], .Float32, dev⟩) (state : MatrixState m n dev) :
    Tensor ⟨#[m, n], .Float32, dev⟩ × MatrixState m n dev :=
  let momentum := Tensor.lerp state.momentum g (1.0 - h.momentum)
  let g := Tensor.lerp g momentum h.momentum
  let g := if bfloat16 then PolarExpress.orthogonalize (x := .BFloat16) g h.nsSteps
    else PolarExpress.orthogonalize (x := .Float32) g h.nsSteps
  let current := Tensor.clampMin (Tensor.matrixNorm g) 1e-6
  let target := Tensor.full #[1, 1] (Float.sqrt (min m n).toFloat) (device := dev)
  let rescale : Tensor ⟨#[1, 1], .Float32, dev⟩ := Tensor.div target current
  let g := g * rescale.broadcastTo #[m, n]
  let (g, second) := reduceVariance g state.second h.beta2
  let lr := h.lr * Float.sqrt (max 1.0 (m.toFloat / n.toFloat))
  let mask := Tensor.ge (g * p) (Tensor.zerosLike p)
  let decay := Tensor.whereSelect mask (Tensor.mulScalar p (lr * h.weightDecay)) (Tensor.zerosLike p)
  (p - (Tensor.mulScalar g lr + decay), { momentum, second })

end Tyr.Optim.NorMuon
