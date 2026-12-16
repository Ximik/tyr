import Tyr.Lib.Optim.Modular.Norm
import Tyr.Lib.Optim.Modular.Budget
import Tyr.Lib.Optim.Modular.Compose
import Tyr.Lib.Optim.Manifolds.Optimizer
import Tyr.Lib.Optim.DualOptimizer

namespace Tyr.Optim.Modular

open Tyr

variable {device : Device}
open Tyr.Optim.Manifolds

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
    value (`reAmbient`/`projectLike`). -/
class MatrixManifoldCarrier (M : Nat → Nat → Type)
    (device : outParam Device) where
  /-- Shapes this manifold family admits. -/
  ShapeOK : Nat → Nat → Prop
  decShapeOK : (m n : Nat) → Decidable (ShapeOK m n)
  /-- Project an ambient matrix to the manifold, given a legality witness. -/
  project : {m n : Nat} → ShapeOK m n → AmbientMatrix (device := device) m n → M m n
  /-- Convert manifold value to its ambient matrix representation. -/
  toMatrix : {m n : Nat} → M m n → AmbientMatrix (device := device) m n
  /-- Replace the ambient contents of an existing manifold value, keeping its
      shape witnesses. Does not re-project; the caller asserts validity. -/
  reAmbient : {m n : Nat} → M m n → AmbientMatrix (device := device) m n → M m n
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
  reAmbient := fun x mat => ⟨mat, x.tall, x.nonempty⟩
  projectLike := fun x mat => Stiefel.project _ _ mat x.tall x.nonempty
  dualMapStep := fun x g lr =>
    DualMapGeometry.dualMapStep x (StiefelTangent.project x g) lr

instance : MatrixManifoldCarrier (fun m n => Grassmann m n .Float32 device) device where
  ShapeOK := MatrixShapeOK
  decShapeOK _ _ := inferInstance
  project := fun h x => Grassmann.project _ _ x h.1 h.2
  toMatrix := fun x => x.matrix
  reAmbient := fun x mat => ⟨mat, x.tall, x.nonempty⟩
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
  reAmbient := fun x mat => ⟨x.square, ⟨asSquare x.square mat, x.val.nonempty⟩⟩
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
  /-- Replace the ambient contents of an existing manifold value. Does not
      re-project; the caller asserts validity. -/
  reAmbient : {n : Nat} → V n → AmbientVector (device := device) (ambientDim n) → V n
  /-- Take one geometry-aware step on the manifold. -/
  dualMapStep : {n : Nat} → V n → AmbientVector (device := device) (ambientDim n) → Float → V n

instance : VectorManifoldCarrier (fun n => Hyperbolic n .Float32 device) device where
  ambientDim n := n + 1
  project := Hyperbolic.project
  toVector := fun x => x.coords
  reAmbient := fun _ x => ⟨x⟩
  dualMapStep := fun x g lr =>
    DualMapGeometry.dualMapStep x (HyperbolicTangent.project x g) lr

/--
Linear layer whose weight is stored on a matrix manifold.

The weight is natively represented by `M out_dim in_dim`, so retractions are
part of the layer-level update path rather than an external afterthought.
-/
structure ManifoldLinear (M : Nat → Nat → Type) [MatrixManifoldCarrier M device]
    (in_dim out_dim : Nat) (hasBias : Bool := true) where
  weight : M out_dim in_dim
  bias : When (AmbientVector (device := device) out_dim) hasBias

namespace ManifoldLinear

private def makeLeafWeight [MatrixManifoldCarrier M device] {in_dim out_dim : Nat}
    (w : M out_dim in_dim) : IO (M out_dim in_dim) := do
  let leaf ← Tensor.parameter (MatrixManifoldCarrier.toMatrix (device := device) w)
  pure (MatrixManifoldCarrier.reAmbient (device := device) w leaf)

/-- Initialize manifold-linear weights by projecting a random matrix. -/
def init [MatrixManifoldCarrier M device] (in_dim out_dim : Nat)
    (hasBias : Bool := true)
    (h : MatrixManifoldCarrier.ShapeOK M out_dim in_dim := by decide)
    : IO (ManifoldLinear (device := device) M in_dim out_dim hasBias) := do
  let w0 ← Tensor.randn #[out_dim, in_dim] false device
  let weight ← makeLeafWeight (MatrixManifoldCarrier.project (device := device) h w0)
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
  let weight' ← makeLeafWeight (MatrixManifoldCarrier.dualMapStep (device := device) lin.weight weightGrad lr)
  let bias' ← When.mapM Tensor.parameter
    (When.zipWith (fun b g => Sub.sub b (Tensor.mulScalar g lr)) lin.bias biasGrad)
  pure { lin with weight := weight', bias := bias' }

end ManifoldLinear

/-- Single vector parameter living natively on a vector manifold. -/
structure ManifoldVectorParam (V : Nat → Type) [VectorManifoldCarrier V device] (n : Nat) where
  value : V n

namespace ManifoldVectorParam

/-- Ensure manifold-vector value is represented by a trainable leaf tensor. -/
private def makeLeafValue [VectorManifoldCarrier V device] {n : Nat}
    (v : V n) : IO (V n) := do
  let leaf ← Tensor.parameter (VectorManifoldCarrier.toVector (device := device) v)
  pure (VectorManifoldCarrier.reAmbient (device := device) v leaf)

/-- Initialize from random ambient coordinates projected to manifold. -/
def init [VectorManifoldCarrier V device] (n : Nat) : IO (ManifoldVectorParam (device := device) V n) := do
  let d := (VectorManifoldCarrier.ambientDim (device := device) (V := V) n)
  let vRaw ← Tensor.randn #[d] false device
  let v ← makeLeafValue (VectorManifoldCarrier.project (device := device) n vRaw)
  pure { value := v }

/-- Apply one dual-map manifold update for this vector parameter. -/
def applyDualMapUpdate [VectorManifoldCarrier V device] {n : Nat}
    (p : ManifoldVectorParam (device := device) V n)
    (grad : AmbientVector (device := device) (VectorManifoldCarrier.ambientDim (device := device) (V := V) n))
    (lr : Float) : IO (ManifoldVectorParam (device := device) V n) := do
  let v' := VectorManifoldCarrier.dualMapStep (device := device) p.value grad lr
  pure { value := ← makeLeafValue v' }

end ManifoldVectorParam

instance [MatrixManifoldCarrier M device] (in_dim out_dim : Nat) (hasBias : Bool) :
    TensorStruct (ManifoldLinear (device := device) M in_dim out_dim hasBias) where
  map f lin := {
    weight := MatrixManifoldCarrier.reAmbient (device := device) lin.weight
      (TensorStruct.map f (MatrixManifoldCarrier.toMatrix (device := device) lin.weight))
    bias := TensorStruct.map f lin.bias
  }
  mapM f lin := do
    let w ← TensorStruct.mapM f (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)
    let bias ← TensorStruct.mapM f lin.bias
    pure { weight := MatrixManifoldCarrier.reAmbient (device := device) lin.weight w, bias }
  fold f init lin :=
    TensorStruct.fold f
      (TensorStruct.fold f init (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)) lin.bias
  mapAtM f role path lin := do
    let w ← TensorStruct.mapAtM f role (path.push "weight")
      (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)
    let bias ← TensorStruct.mapAtM f role (path.push "bias") lin.bias
    pure { weight := MatrixManifoldCarrier.reAmbient (device := device) lin.weight w, bias }
  foldAt f role path init lin :=
    TensorStruct.foldAt f role (path.push "bias")
      (TensorStruct.foldAt f role (path.push "weight") init
        (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)) lin.bias

instance [VectorManifoldCarrier V device] (n : Nat) : TensorStruct (ManifoldVectorParam (device := device) V n) where
  map f p := {
    value := VectorManifoldCarrier.reAmbient (device := device) p.value
      (TensorStruct.map f (VectorManifoldCarrier.toVector (device := device) p.value))
  }
  mapM f p := do
    let v ← TensorStruct.mapM f (VectorManifoldCarrier.toVector (device := device) p.value)
    pure { value := VectorManifoldCarrier.reAmbient (device := device) p.value v }
  fold f init p := TensorStruct.fold f init (VectorManifoldCarrier.toVector (device := device) p.value)
  mapAtM f role path p := do
    let v ← TensorStruct.mapAtM f role (path.push "value") (VectorManifoldCarrier.toVector (device := device) p.value)
    pure { value := VectorManifoldCarrier.reAmbient (device := device) p.value v }
  foldAt f role path init p :=
    TensorStruct.foldAt f role (path.push "value") init (VectorManifoldCarrier.toVector (device := device) p.value)

instance {P : StaticSpec → Prop} [MatrixManifoldCarrier M device] (in_dim out_dim : Nat)
    [TensorStructFor.Fact (P ⟨#[out_dim, in_dim], .Float32, device⟩)]
    [TensorStructFor.Fact (P ⟨#[out_dim], .Float32, device⟩)] (hasBias : Bool) :
    TensorStructFor P (ManifoldLinear (device := device) M in_dim out_dim hasBias) where
  map f lin := {
    weight := MatrixManifoldCarrier.reAmbient (device := device) lin.weight
      (TensorStructFor.map f (MatrixManifoldCarrier.toMatrix (device := device) lin.weight))
    bias := TensorStructFor.map f lin.bias
  }
  mapM f lin := do
    let w ← TensorStructFor.mapM f (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)
    let bias ← TensorStructFor.mapM f lin.bias
    pure { weight := MatrixManifoldCarrier.reAmbient (device := device) lin.weight w, bias }
  fold f init lin :=
    TensorStructFor.fold f
      (TensorStructFor.fold f init (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)) lin.bias

instance {P : StaticSpec → Prop} [VectorManifoldCarrier V device] (n : Nat)
    [TensorStructFor.Fact
      (P ⟨#[VectorManifoldCarrier.ambientDim (device := device) (V := V) n], .Float32, device⟩)] :
    TensorStructFor P (ManifoldVectorParam (device := device) V n) where
  map f p := {
    value := VectorManifoldCarrier.reAmbient (device := device) p.value
      (TensorStructFor.map f (VectorManifoldCarrier.toVector (device := device) p.value))
  }
  mapM f p := do
    let v ← TensorStructFor.mapM f (VectorManifoldCarrier.toVector (device := device) p.value)
    pure { value := VectorManifoldCarrier.reAmbient (device := device) p.value v }
  fold f init p := TensorStructFor.fold f init (VectorManifoldCarrier.toVector (device := device) p.value)

instance {P : StaticSpec → Prop} [VectorManifoldCarrier V device] (n : Nat)
    [TensorStructFor.Fact
      (P ⟨#[VectorManifoldCarrier.ambientDim (device := device) (V := V) n], .Float32, device⟩)] :
    TensorStructZip P (ManifoldVectorParam (device := device) V n) where
  zipWith f a b := {
    value := VectorManifoldCarrier.reAmbient (device := device) a.value
      (TensorStructZip.zipWith f (VectorManifoldCarrier.toVector (device := device) a.value)
        (VectorManifoldCarrier.toVector (device := device) b.value))
  }

instance [MatrixManifoldCarrier M device] (in_dim out_dim : Nat) [NeZero in_dim] [NeZero out_dim]
    (hasBias : Bool) : NormedModule (ManifoldLinear (device := device) M in_dim out_dim hasBias) where
  norm lin := do
    let weightNorm ← Tensor.spectralNorm? (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)
    pure <| match lin.bias.toOption with
      | some b => max weightNorm (Tensor.l2Norm b)
      | none => weightNorm
  dualNorm lin := do
    let weightDual ← Tensor.nuclearNorm? (MatrixManifoldCarrier.toMatrix (device := device) lin.weight)
    pure <| match lin.bias.toOption with
      | some b => weightDual + Tensor.l2Norm b
      | none => weightDual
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
  normalizeDual lin :=
    let w := MatrixManifoldCarrier.toMatrix (device := device) lin.weight
    let fnorm := Tensor.frobeniusNorm w
    let w' := if fnorm == 0.0 then w else Tensor.mulScalar w (1.0 / fnorm)
    let weight := MatrixManifoldCarrier.projectLike (device := device) lin.weight w'
    let bias := lin.bias.map fun b =>
      let bNorm := Tensor.l2Norm b
      if bNorm == 0.0 then b else Tensor.mulScalar b (1.0 / bNorm)
    { lin with weight, bias }

instance [VectorManifoldCarrier V device] (n : Nat) :
    NormedModule (ManifoldVectorParam (device := device) V n) where
  norm p := pure (Tensor.l2Norm (VectorManifoldCarrier.toVector (device := device) p.value))
  dualNorm p := pure (Tensor.l2Norm (VectorManifoldCarrier.toVector (device := device) p.value))
  nu _ := pure 1.0
  mu _ := pure 1.0
  normalize p :=
    let n' := n
    let v := VectorManifoldCarrier.toVector (device := device) p.value
    let d := Tensor.l2Norm v
    let v' := if d == 0.0 then v else Tensor.mulScalar v (1.0 / d)
    pure { value := VectorManifoldCarrier.project (device := device) n' v' }
  normalizeDual p :=
    let n' := n
    let v := VectorManifoldCarrier.toVector (device := device) p.value
    let d := Tensor.l2Norm v
    let v' := if d == 0.0 then v else Tensor.mulScalar v (1.0 / d)
    { value := VectorManifoldCarrier.project (device := device) n' v' }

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

/-- Cotangent payload for `ManifoldLinear (device := device)`: weight cotangent plus a bias cotangent exactly when the layer has a bias. -/
abbrev ManifoldLinearCotangent (in_dim out_dim : Nat) (hasBias : Bool) :=
  AmbientMatrix (device := device) out_dim in_dim × When (AmbientVector (device := device) out_dim) hasBias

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
  Cotangent _ := ManifoldLinearCotangent (device := device) in_dim out_dim hasBias
  applyUpdate lin g lr := ManifoldLinear.applyDualMapUpdate lin g.1 g.2 lr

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

private def meanOrOne (xs : Array Float) : Float :=
  if xs.isEmpty then 1.0 else xs.foldl (fun acc x => acc + x) 0.0 / xs.size.toFloat

/--
Compile a matrix-group budget multiplier from modular sensitivities of
manifold-native modules and inject it into `DualOptimizer.Config`.
-/
def applyMatrixBudgetFromModules [NormedModule M]
    (optCfg : Tyr.Optim.DualOptimizer.Config)
    (budgetCfg : BudgetConfig := {})
    (modules : Array M)
    : Except String Tyr.Optim.DualOptimizer.Config := do
  let scales ← sequentialDownstreamScales budgetCfg modules
  let matrixMul := meanOrOne scales
  pure { optCfg with
    useModularBudget := true
    budget := { optCfg.budget with matrix := matrixMul } }

end Tyr.Optim.Modular
