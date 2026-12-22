import Tyr.Core.TensorStruct.Indexed
import Tyr.Lib.Optim.Modular.Norm
import Tyr.Lib.Optim.Modular.Budget
import Tyr.Lib.Optim.Modular.Compose
import Tyr.Lib.Optim.DualMap

namespace Tyr.Optim.Modular

open Tyr

variable {device : Device}
open Tyr.Manifolds

/-- Ambient matrix type for manifold carriers: Float32 weights with
    explicit placement, matching the carrier instances' manifold types. -/
abbrev AmbientMatrix (m n : Nat) (device : Device := .CPU) : Type :=
  Tensor { shape := #[m, n], dtype := .Float32, device }

/-- Ambient vector type for manifold carriers. -/
abbrev AmbientVector (n : Nat) (device : Device := .CPU) : Type :=
  Tensor { shape := #[n], dtype := .Float32, device }

/-- Shape-legality constraint for manifold-carrier matrices: at least as many
    rows as columns (the square case included), and at least one column. A
    reducible abbrev so `decide` discharges it at concrete call sites. -/
abbrev MatrixShapeOK (m n : Nat) : Prop := n ≤ m ∧ 0 < n

/-- Matrix-manifold carrier interface for manifold-native linear layers.

    Each carrier states which `m × n` shapes it admits. Shape-legality
    witnesses travel as plain proof arguments on `project` (discharged by
    `decide` at concrete call sites) or are reused from an existing manifold
    value (`projectLike`). -/
class MatrixManifoldCarrier (M : Nat → Nat → Type)
    (device : outParam Device) where
  /-- Shapes this manifold family admits. -/
  ShapeOK : Nat → Nat → Prop
  decShapeOK : (m n : Nat) → Decidable (ShapeOK m n)
  /-- Project an ambient matrix to the manifold, given a legality witness. -/
  project : {m n : Nat} → ShapeOK m n → AmbientMatrix (device := device) m n → M m n
  /-- Convert manifold value to its ambient matrix representation. -/
  toMatrix : {m n : Nat} → M m n → AmbientMatrix (device := device) m n
  /-- The point with the given matrix, unchanged, if the matrix is on the
      manifold within `tolerance`. -/
  ofMatrix? : {m n : Nat} → ShapeOK m n → AmbientMatrix (device := device) m n →
    (tolerance : Float) → Except String (M m n)
  /-- The same point with its matrix as an independent autograd leaf. -/
  parameter : {m n : Nat} → M m n → IO (M m n)
  /-- Re-project onto the manifold, reusing an existing value's witnesses. -/
  projectLike : {m n : Nat} → M m n → AmbientMatrix (device := device) m n → M m n
  /-- Take one geometry-aware step and retract on-manifold. -/
  dualMapStep : {m n : Nat} → M m n → AmbientMatrix (device := device) m n → Float → M m n

instance {M : Nat → Nat → Type} [MatrixManifoldCarrier M device] (m n : Nat) :
    Decidable (MatrixManifoldCarrier.ShapeOK M m n) :=
  MatrixManifoldCarrier.decShapeOK m n

instance : MatrixManifoldCarrier (fun m n => Stiefel m n .Float32 device) device where
  ShapeOK := MatrixShapeOK
  decShapeOK _ _ := inferInstance
  project := fun h x => Stiefel.project _ _ x h.1 h.2
  toMatrix := fun x => x.matrix
  ofMatrix? := fun h x tolerance => Stiefel.ofMatrix? _ _ x tolerance h.1 h.2
  parameter := Stiefel.parameter
  projectLike := fun x mat => Stiefel.project _ _ mat x.tall x.nonempty
  dualMapStep := fun x g lr =>
    DualMapGeometry.dualMapStep x (StiefelTangent.project x g) lr

instance : MatrixManifoldCarrier (fun m n => Grassmann m n .Float32 device) device where
  ShapeOK := MatrixShapeOK
  decShapeOK _ _ := inferInstance
  project := fun h x => Grassmann.project _ _ x h.1 h.2
  toMatrix := fun x => x.matrix
  ofMatrix? := fun h x tolerance => Grassmann.ofMatrix? _ _ x tolerance h.1 h.2
  parameter := Grassmann.parameter
  projectLike := fun x mat => Grassmann.project _ _ mat x.tall x.nonempty
  dualMapStep := fun x g lr =>
    DualMapGeometry.dualMapStep x (GrassmannTangent.project x g) lr

/-- Orthogonal manifold viewed in matrix-family form; only square shapes exist. -/
structure OrthogonalMatrix (m n : Nat) (device : Device := .CPU) where
  square : m = n
  val : Orthogonal n .Float32 device

/-- The underlying square orthogonal matrix. -/
def OrthogonalMatrix.matrix {m n : Nat} (x : OrthogonalMatrix m n device) : AmbientMatrix (device := device) n n :=
  x.val.matrix

private def asSquare {m n : Nat} (h : m = n) (mat : AmbientMatrix (device := device) m n) :
    AmbientMatrix (device := device) n n :=
  cast (congrArg (fun k => AmbientMatrix (device := device) k n) h) mat

instance : MatrixManifoldCarrier (fun m n => OrthogonalMatrix m n device) device where
  ShapeOK m n := m = n ∧ 0 < n
  decShapeOK _ _ := inferInstance
  project := fun h mat => ⟨h.1, Orthogonal.project _ (asSquare h.1 mat) h.2⟩
  toMatrix := fun x => cast (congrArg (fun k => AmbientMatrix (device := device) k _) x.square.symm) x.matrix
  ofMatrix? := fun h mat tolerance => do
    pure ⟨h.1, ← Orthogonal.ofMatrix? _ (asSquare h.1 mat) tolerance h.2⟩
  parameter := fun x => do pure ⟨x.square, ← x.val.parameter⟩
  projectLike := fun x mat => ⟨x.square, Orthogonal.project _ (asSquare x.square mat) x.val.nonempty⟩
  dualMapStep := fun x g lr =>
    ⟨x.square, DualMapGeometry.dualMapStep x.val (OrthogonalTangent.fromAmbient x.val (asSquare x.square g)) lr⟩

/-- Vector-manifold carrier interface where ambient dimension may differ from intrinsic one. -/
class VectorManifoldCarrier (V : Nat → Type)
    (device : outParam Device) where
  /-- Ambient coordinate dimension for intrinsic manifold dimension `n`. -/
  ambientDim : Nat → Nat
  /-- Project ambient vector coordinates to the manifold. -/
  project : (n : Nat) → AmbientVector (device := device) (ambientDim n) → V n
  /-- Convert manifold value to ambient coordinates. -/
  toVector : {n : Nat} → V n → AmbientVector (device := device) (ambientDim n)
  /-- The point with the given coordinates, unchanged, if they are on the
      manifold within `tolerance`. -/
  ofVector? : (n : Nat) → AmbientVector (device := device) (ambientDim n) →
    (tolerance : Float) → Except String (V n)
  /-- The same point with its coordinates as an independent autograd leaf. -/
  parameter : {n : Nat} → V n → IO (V n)
  /-- Take one geometry-aware step on the manifold. -/
  dualMapStep : {n : Nat} → V n → AmbientVector (device := device) (ambientDim n) → Float → V n

instance : VectorManifoldCarrier (fun n => Hyperbolic n .Float32 device) device where
  ambientDim n := n + 1
  project := Hyperbolic.project
  toVector := fun x => x.coords
  ofVector? := Hyperbolic.ofCoords?
  parameter := Hyperbolic.parameter
  dualMapStep := fun x g lr =>
    DualMapGeometry.dualMapStep x (HyperbolicTangent.project x g) lr

/--
Linear layer whose weight has type `M out_dim in_dim`.

With a matrix manifold as `M` the weight is a point of it, so retractions are
part of the layer-level update path rather than an external afterthought. With
plain matrices as `M` (`AmbientLinear`) the same record holds what is not a
point: a gradient or optimizer state.
-/
structure ManifoldLinear (M : Nat → Nat → Type)
    (in_dim out_dim : Nat) (hasBias : Bool := true) where
  weight : M out_dim in_dim
  bias : When (AmbientVector (device := device) out_dim) hasBias

/-- `ManifoldLinear` over plain matrices: gradients and optimizer state of a
    manifold-linear layer. -/
abbrev AmbientLinear (in_dim out_dim : Nat) (device : Device := .CPU) (hasBias : Bool := true) :=
  ManifoldLinear (device := device) (fun m n => AmbientMatrix m n device) in_dim out_dim hasBias

namespace ManifoldLinear

/-- The layer's tensors as plain matrices, sharing the layer's autograd leaves. -/
def toAmbient [MatrixManifoldCarrier M device] {in_dim out_dim : Nat} {hasBias : Bool}
    (lin : ManifoldLinear (device := device) M in_dim out_dim hasBias) :
    AmbientLinear in_dim out_dim device hasBias :=
  { weight := MatrixManifoldCarrier.toMatrix (device := device) lin.weight, bias := lin.bias }

/-- Initialize manifold-linear weights by projecting a random matrix. -/
def init [MatrixManifoldCarrier M device] (in_dim out_dim : Nat)
    (hasBias : Bool := true)
    (h : MatrixManifoldCarrier.ShapeOK M out_dim in_dim := by decide)
    : IO (ManifoldLinear (device := device) M in_dim out_dim hasBias) := do
  let w0 ← Tensor.randn #[out_dim, in_dim] false device
  let weight ← MatrixManifoldCarrier.parameter (device := device)
    (MatrixManifoldCarrier.project (device := device) (M := M) h w0)
  let bias ← When.build hasBias (Tensor.parameter (Tensor.zeros #[out_dim] (device := device)))
  pure { weight, bias }

/-- Forward pass for `[batch, in_dim] -> [batch, out_dim]`. -/
def forward2d [MatrixManifoldCarrier M device] {in_dim out_dim batch : Nat} {hasBias : Bool}
    (lin : ManifoldLinear (device := device) M in_dim out_dim hasBias)
    (x : AmbientMatrix (device := device) batch in_dim) : AmbientMatrix (device := device) batch out_dim :=
  let y := Tensor.linear x (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)
  match lin.bias.toOption with
  | some b => Add.add y (Tensor.broadcastTo b #[batch, out_dim])
  | none => y

/-- Apply a manifold-native step to weights and an Euclidean step to bias. -/
def applyDualMapUpdate [MatrixManifoldCarrier M device] {in_dim out_dim : Nat} {hasBias : Bool}
    (lin : ManifoldLinear (device := device) M in_dim out_dim hasBias)
    (weightGrad : AmbientMatrix (device := device) out_dim in_dim)
    (biasGrad : When (AmbientVector (device := device) out_dim) hasBias)
    (lr : Float) : IO (ManifoldLinear (device := device) M in_dim out_dim hasBias) := do
  let weight' ← MatrixManifoldCarrier.parameter (device := device)
    (MatrixManifoldCarrier.dualMapStep (device := device) lin.weight weightGrad lr)
  let bias' ← When.mapM Tensor.parameter
    (When.zipWith (fun b g => Sub.sub b (Tensor.mulScalar g lr)) lin.bias biasGrad)
  pure { lin with weight := weight', bias := bias' }

end ManifoldLinear

/-- Single vector parameter living natively on a vector manifold. -/
structure ManifoldVectorParam (V : Nat → Type) [VectorManifoldCarrier V device] (n : Nat) where
  value : V n

namespace ManifoldVectorParam

/-- Initialize from random ambient coordinates projected to manifold. -/
def init [VectorManifoldCarrier V device] (n : Nat) : IO (ManifoldVectorParam (device := device) V n) := do
  let d := (VectorManifoldCarrier.ambientDim (device := device) (V := V) n)
  let vRaw ← Tensor.randn #[d] false device
  let v ← VectorManifoldCarrier.parameter (device := device)
    (VectorManifoldCarrier.project (device := device) (V := V) n vRaw)
  pure { value := v }

/-- Apply one dual-map manifold update for this vector parameter. -/
def applyDualMapUpdate [VectorManifoldCarrier V device] {n : Nat}
    (p : ManifoldVectorParam (device := device) V n)
    (grad : AmbientVector (device := device) (VectorManifoldCarrier.ambientDim (device := device) (V := V) n))
    (lr : Float) : IO (ManifoldVectorParam (device := device) V n) := do
  let v' := VectorManifoldCarrier.dualMapStep (device := device) p.value grad lr
  pure { value := ← VectorManifoldCarrier.parameter (device := device) v' }

end ManifoldVectorParam

instance (in_dim out_dim : Nat) (hasBias : Bool) [TensorStruct (M out_dim in_dim)] :
    TensorStruct (ManifoldLinear (device := device) M in_dim out_dim hasBias) where
  map f lin := { weight := TensorStruct.map f lin.weight, bias := TensorStruct.map f lin.bias }
  mapM f lin := do
    let weight ← TensorStruct.mapM f lin.weight
    let bias ← TensorStruct.mapM f lin.bias
    pure { weight, bias }
  fold f init lin := TensorStruct.fold f (TensorStruct.fold f init lin.weight) lin.bias
  mapAtM f role path lin := do
    let weight ← TensorStruct.mapAtM f role (path.push "weight") lin.weight
    let bias ← TensorStruct.mapAtM f role (path.push "bias") lin.bias
    pure { weight, bias }
  foldAt f role path init lin :=
    TensorStruct.foldAt f role (path.push "bias")
      (TensorStruct.foldAt f role (path.push "weight") init lin.weight) lin.bias

instance {P : StaticSpec → Prop} (in_dim out_dim : Nat) (hasBias : Bool)
    [TensorStructFor P (M out_dim in_dim)]
    [TensorStructFor.Fact (P ⟨#[out_dim], .Float32, device⟩)] :
    TensorStructFor P (ManifoldLinear (device := device) M in_dim out_dim hasBias) where
  map f lin := { weight := TensorStructFor.map f lin.weight, bias := TensorStructFor.map f lin.bias }
  mapM f lin := do
    let weight ← TensorStructFor.mapM f lin.weight
    let bias ← TensorStructFor.mapM f lin.bias
    pure { weight, bias }
  fold f init lin := TensorStructFor.fold f (TensorStructFor.fold f init lin.weight) lin.bias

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

/-- Convenience alias: manifold-linear with Stiefel-constrained weights. -/
abbrev StiefelLinear (in_dim out_dim : Nat) (device : Device := .CPU) (hasBias : Bool := true) :=
  ManifoldLinear (device := device) (fun m n => Stiefel m n .Float32 device) in_dim out_dim hasBias

/-- Convenience alias: manifold-linear with Grassmann-constrained weights. -/
abbrev GrassmannLinear (in_dim out_dim : Nat) (device : Device := .CPU) (hasBias : Bool := true) :=
  ManifoldLinear (device := device) (fun m n => Grassmann m n .Float32 device) in_dim out_dim hasBias

/-- Convenience alias: manifold-linear with orthogonal square weights. -/
abbrev OrthogonalLinear (dim : Nat) (device : Device := .CPU) (hasBias : Bool := true) :=
  ManifoldLinear (device := device) (fun m n => OrthogonalMatrix m n device) dim dim hasBias

/-- Convenience alias: single hyperbolic vector parameter. -/
abbrev HyperbolicVector (n : Nat) (device : Device := .CPU) :=
  ManifoldVectorParam (device := device) (fun n => Hyperbolic n .Float32 device) n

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

instance [MatrixManifoldCarrier M device] (in_dim out_dim : Nat) (hasBias : Bool) :
    ManifoldUpdatable (ManifoldLinear (device := device) M in_dim out_dim hasBias) where
  Cotangent _ := AmbientLinear in_dim out_dim device hasBias
  applyUpdate lin g lr := ManifoldLinear.applyDualMapUpdate lin g.weight g.bias lr

instance [VectorManifoldCarrier V device] (n : Nat) :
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
