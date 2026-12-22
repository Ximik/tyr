import Tyr.Lib.Module.Manifold
import Tyr.Lib.Optim.Modular.Norm
import Tyr.Lib.Optim.Modular.Compose
import Tyr.Lib.Optim.DualMap

/-! Optimization of layers whose parameters are points of a manifold: their
steps, modular norms and composable updates. -/

namespace Tyr.Optim.Modular

open Tyr
open Tyr.Module
open Tyr.Manifolds

variable {device : Device}

/-- The geometry-aware step of a matrix-manifold carrier. -/
class MatrixManifoldStep (M : Nat → Nat → Type) (device : outParam Device) where
  /-- Take one geometry-aware step and retract on-manifold. -/
  dualMapStep : {m n : Nat} → M m n → AmbientMatrix (device := device) m n → Float → M m n

instance : MatrixManifoldStep (fun m n => Stiefel m n .Float32 device) device where
  dualMapStep := fun x g lr =>
    DualMapGeometry.dualMapStep x (StiefelTangent.project x g) lr

instance : MatrixManifoldStep (fun m n => Grassmann m n .Float32 device) device where
  dualMapStep := fun x g lr =>
    DualMapGeometry.dualMapStep x (GrassmannTangent.project x g) lr

instance : MatrixManifoldStep (fun m n => OrthogonalMatrix m n device) device where
  dualMapStep := fun x g lr =>
    ⟨x.square, DualMapGeometry.dualMapStep x.val
      (OrthogonalTangent.fromAmbient x.val (OrthogonalMatrix.asSquare x.square g)) lr⟩

/-- The geometry-aware step of a vector-manifold carrier. -/
class VectorManifoldStep (V : Nat → Type) (device : outParam Device) [VectorManifoldCarrier V device] where
  /-- Take one geometry-aware step on the manifold. -/
  dualMapStep : {n : Nat} → V n →
    AmbientVector (device := device) (VectorManifoldCarrier.ambientDim (device := device) (V := V) n) → Float → V n

instance : VectorManifoldStep (fun n => Hyperbolic n .Float32 device) device where
  dualMapStep := fun x g lr =>
    DualMapGeometry.dualMapStep x (HyperbolicTangent.project x g) lr

/-- Apply a manifold-native step to weights and an Euclidean step to bias. -/
def _root_.Tyr.Module.ManifoldLinear.applyDualMapUpdate [MatrixManifoldCarrier M device] [MatrixManifoldStep M device] {in_dim out_dim : Nat} {hasBias : Bool}
    (lin : ManifoldLinear (device := device) M in_dim out_dim hasBias)
    (weightGrad : AmbientMatrix (device := device) out_dim in_dim)
    (biasGrad : When (AmbientVector (device := device) out_dim) hasBias)
    (lr : Float) : IO (ManifoldLinear (device := device) M in_dim out_dim hasBias) := do
  let weight' ← MatrixManifoldCarrier.parameter (device := device)
    (MatrixManifoldStep.dualMapStep (device := device) lin.weight weightGrad lr)
  let bias' ← When.mapM Tensor.parameter
    (When.zipWith (fun b g => Sub.sub b (Tensor.mulScalar g lr)) lin.bias biasGrad)
  pure { lin with weight := weight', bias := bias' }

/-- Apply one dual-map manifold update for this vector parameter. -/
def _root_.Tyr.Module.ManifoldVectorParam.applyDualMapUpdate [VectorManifoldCarrier V device] [VectorManifoldStep V device] {n : Nat}
    (p : ManifoldVectorParam (device := device) V n)
    (grad : AmbientVector (device := device) (VectorManifoldCarrier.ambientDim (device := device) (V := V) n))
    (lr : Float) : IO (ManifoldVectorParam (device := device) V n) := do
  let v' := VectorManifoldStep.dualMapStep (device := device) p.value grad lr
  pure { value := ← VectorManifoldCarrier.parameter (device := device) v' }

instance [MatrixManifoldCarrier M device] (in_dim out_dim : Nat) [NeZero in_dim] [NeZero out_dim]
    (hasBias : Bool) : NormedModule (ManifoldLinear (device := device) M in_dim out_dim hasBias) where
  norm lin := do
    let weightNorm ← Tensor.spectralNorm? (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)
    pure <| match lin.bias.toOption with
      | some b => max weightNorm (Tensor.l2Norm b)
      | none => weightNorm
  nu lin := Tensor.spectralNorm? (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)
  mu _ := pure 1.0
  normalize lin := do
    let w := MatrixManifoldCarrier.toMatrix (device := device) lin.weight
    let sNorm ← Tensor.spectralNorm? w
    let w' := if sNorm == 0.0 then w else Tensor.mulScalar w (1.0 / sNorm)
    let weight := MatrixManifoldCarrier.projectLike (device := device) lin.weight w'
    let bias := lin.bias.map fun b =>
      let bNorm := Tensor.l2Norm b
      if bNorm == 0.0 then b else Tensor.mulScalar b (1.0 / bNorm)
    pure { lin with weight, bias }

instance [VectorManifoldCarrier V device] (n : Nat) :
    NormedModule (ManifoldVectorParam (device := device) V n) where
  norm p := pure (Tensor.l2Norm (VectorManifoldCarrier.toVector (device := device) p.value))
  nu _ := pure 1.0
  mu _ := pure 1.0
  normalize p :=
    let n' := n
    let v := VectorManifoldCarrier.toVector (device := device) p.value
    let d := Tensor.l2Norm v
    let v' := if d == 0.0 then v else Tensor.mulScalar v (1.0 / d)
    pure { value := VectorManifoldCarrier.project (device := device) n' v' }

/--
Composable manifold-update interface.

This decouples "what manifold-native step to run" from "how modules are nested",
so product/sequential structures can be updated without dedicated manifold types.
-/
class ManifoldUpdatable (P : Type) where
  Cotangent : P → Type
  applyUpdate : (params : P) → Cotangent params → Float → IO P

namespace ManifoldUpdatable

/-- Apply one manifold-native update step. -/
def step [ManifoldUpdatable P] (params : P) (grad : ManifoldUpdatable.Cotangent params) (lr : Float) : IO P :=
  ManifoldUpdatable.applyUpdate params grad lr

instance [MatrixManifoldCarrier M device] [MatrixManifoldStep M device] (in_dim out_dim : Nat) (hasBias : Bool) :
    ManifoldUpdatable (ManifoldLinear (device := device) M in_dim out_dim hasBias) where
  Cotangent _ := AmbientLinear in_dim out_dim device hasBias
  applyUpdate lin g lr := ManifoldLinear.applyDualMapUpdate lin g.weight g.bias lr

instance [VectorManifoldCarrier V device] [VectorManifoldStep V device] (n : Nat) :
    ManifoldUpdatable (ManifoldVectorParam (device := device) V n) where
  Cotangent _ := AmbientVector (device := device) (VectorManifoldCarrier.ambientDim (device := device) (V := V) n)
  applyUpdate p g lr := ManifoldVectorParam.applyDualMapUpdate p g lr

instance [ManifoldUpdatable A] [ManifoldUpdatable B] : ManifoldUpdatable (A × B) where
  Cotangent p := ManifoldUpdatable.Cotangent p.1 × ManifoldUpdatable.Cotangent p.2
  applyUpdate p g lr := do
    let first ← ManifoldUpdatable.applyUpdate p.1 g.1 lr
    let second ← ManifoldUpdatable.applyUpdate p.2 g.2 lr
    pure (first, second)

instance [ManifoldUpdatable M₁] [ManifoldUpdatable M₂] :
    ManifoldUpdatable (Sequential M₁ M₂) where
  Cotangent net := ManifoldUpdatable.Cotangent net.first × ManifoldUpdatable.Cotangent net.second
  applyUpdate net g lr := do
    let first ← ManifoldUpdatable.applyUpdate net.first g.1 lr
    let second ← ManifoldUpdatable.applyUpdate net.second g.2 lr
    pure { first, second }

end ManifoldUpdatable

end Tyr.Optim.Modular
