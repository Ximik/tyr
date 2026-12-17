/-
  Tyr/Lib/Optim/DistAdam.lean

  AdamW with decoupled weight decay and bias correction, computed in Float32
  whatever the parameter's dtype.
-/
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive
import Tyr.Core.Typed.Neural

namespace Tyr.Optim.DistAdam

open Tyr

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
def update {s : Shape} {d : DType} [DType.RealFloating d] {dev : Device} (cfg : Config) (lrMul wdMul : Float)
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

end Tyr.Optim.DistAdam
