import LeanTest
import Tyr.Lib.Manifolds.Sphere
import Tyr.Lib.Manifolds.Oblique
import Tyr.Lib.Manifolds.Positive
import Tyr.Lib.Manifolds.PoincareBall
import Tyr.Lib.Manifolds.PositiveDefinite
import Tyr.Lib.Manifolds.PSD
import Tyr.Lib.Manifolds.FixedRank
import Tyr.Lib.Manifolds.Grassmann
import Tyr.Lib.Manifolds.Hyperbolic

namespace Tests.AdditionalManifolds

open LeanTest
open Tyr
open Tyr.Manifolds

@[test]
def testSphereProjectionKeepsUnitNorm : IO Unit := do
  let x0 ← Tensor.randn #[16] false
  let x := Sphere.project 16 x0
  let n := Tensor.l2Norm x.coords
  LeanTest.assertTrue (Float.abs (n - 1.0) < 1e-5)
    s!"Expected sphere norm 1, got {n}"

@[test]
def testObliqueColumnsUnit : IO Unit := do
  let w0 ← Tensor.randn #[12, 5] false
  let w := Oblique.project 12 5 w0
  let wtW := Tensor.mm (Tensor.transpose2d w.matrix) w.matrix
  let d := Tensor.diag wtW
  let onesV := Tensor.ones #[5]
  LeanTest.assertTrue (Tensor.l2Norm (d - onesV) < 1e-4)
    "Expected oblique columns to have unit norm"

@[test]
def testPositiveProjectionPositiveEntries : IO Unit := do
  let a0 ← Tensor.randn #[8, 8] false
  let p := Positive.project 8 8 a0
  let values := p.matrix.raw.getValues
  for i in [:values.size] do
    LeanTest.assertTrue (values[i]! > 0.0)
      s!"Expected all entries > 0, found {values[i]!}"

@[test]
def testPoincareProjectionInsideBall : IO Unit := do
  let x0 ← Tensor.randn #[10] false
  let x := PoincareBall.project 10 (Tensor.mulScalar x0 10.0)
  let n := Tensor.l2Norm x.coords
  LeanTest.assertTrue (n < 1.0)
    s!"Expected poincare point norm < 1, got {n}"

@[test]
def testSPDProjectionSymmetric : IO Unit := do
  let a0 ← Tensor.randn #[6, 6] false
  let x := SymmetricPositiveDefinite.project 6 a0
  let symErr := x.matrix - Tensor.transpose2d x.matrix
  let e := Tensor.frobeniusNorm symErr
  LeanTest.assertTrue (e < 1e-5)
    s!"Expected SPD projection symmetric, error {e}"

@[test]
def testElliptopeRowsUnit : IO Unit := do
  let y0 ← Tensor.randn #[9, 4] false
  let y := Elliptope.project 9 4 y0
  let rn := Tensor.rowNorms y.factor
  let onesV := Tensor.ones #[9]
  LeanTest.assertTrue (Tensor.l2Norm (rn - onesV) < 1e-4)
    "Expected elliptope rows to have unit norm"

@[test]
def testFixedRankProjectionIsClosestOfItsRank : IO Unit := do
  let a0 ← Tensor.randn #[8, 6] false
  let x ← IO.ofExcept (FixedRank.project? 8 6 3 a0)
  -- The truncated SVD leaves exactly the trailing singular values as residual.
  let (_, s, _) ← IO.ofExcept (Tensor.svdReduced? a0)
  let tail : Tensor ⟨#[3], .Float32, .CPU⟩ := Tensor.slice s 0 3 3
  let residual := Tensor.frobeniusNorm (Sub.sub a0 x.toMatrix)
  LeanTest.assertTrue (Float.abs (residual - Tensor.l2Norm tail) < 1e-4)
    s!"Expected the residual to be the norm of the dropped singular values, got {residual}"
  -- A wide input is factored through its transpose.
  let wide := Tensor.transpose2d a0
  let y ← IO.ofExcept (FixedRank.project? 6 8 3 wide)
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub y.toMatrix (Tensor.transpose2d x.toMatrix)) < 1e-4)
    "Expected the projection of a transpose to be the transpose of the projection"

example (_x : Sphere 3) (_v : Tensor { shape := #[4], dtype := .Float32, device := .CPU }) : True := by
  fail_if_success
    have _ := SphereTangent.project _x _v
  trivial

example (_x : Sphere 3) (_v : Tensor { shape := #[3], dtype := .Float64, device := .CPU }) : True := by
  fail_if_success
    have _ := SphereTangent.project _x _v
  trivial

example {_otherDevice : Device} (_x : PoincareBall 3 .Float64 (.CPU)) : True := by
  fail_if_success
    have _wrongDevice : PoincareBall 3 .Float64 (_otherDevice) := _x
  fail_if_success
    have _wrongShape : PoincareBall 4 .Float64 (.CPU) := _x
  trivial

@[test]
def testIndexedSphereTangentAndRetraction : IO Unit := do
  -- The zero-input fallback must retain both dtype and placement.
  let zero : Tensor ⟨#[4], .Float64, .CPU⟩ := Tensor.zerosFor _
  let x := Sphere.project 4 zero
  LeanTest.assertTrue (Float.abs (Tensor.l2Norm x.coords - 1.0) < 1e-12)
    "Zero-vector projection should produce a unit Float64 sphere point"
  let half : Tensor ⟨#[2], .Float64, .CPU⟩ := Tensor.zerosFor _
  let direction := Tensor.cat (Tensor.onesLike half) half 0
  let v := SphereTangent.project x direction
  LeanTest.assertTrue (Tensor.l2Norm v.vec > 0.0)
    "Fixture should exercise a nonzero tangent"
  let dot := Tensor.item (Tensor.sumAll (Mul.mul x.coords v.vec))
  LeanTest.assertTrue (Float.abs dot < 1e-12)
    "Projected sphere tangent must be orthogonal to its point"
  let y : Sphere 4 .Float64 (.CPU) := DifferentiableManifold.retract x v
  LeanTest.assertTrue (Float.abs (Tensor.l2Norm y.coords - 1.0) < 1e-12)
    "Retraction must retain the unit sphere constraint"
  let geodesic : Sphere 4 .Float64 (.CPU) := DifferentiableManifold.exp x v
  LeanTest.assertTrue (Float.abs (Tensor.l2Norm geodesic.coords - 1.0) < 1e-12)
    "Exponential map must retain the unit sphere constraint"
  let tangent : SphereTangent 4 .Float64 (.CPU) :=
    DifferentiableManifold.zeroTangent x
  LeanTest.assertEqual (Tensor.l2Norm tangent.vec) 0.0
    "Zero tangent should retain the point's full specification"

@[test]
def testIndexedPoincareRetraction : IO Unit := do
  let zero : Tensor ⟨#[3], .Float64, .CPU⟩ := Tensor.zerosFor _
  let x := PoincareBall.project 3 (Tensor.onesLike zero)
  let tangent : PoincareBallTangent 3 .Float64 (.CPU) :=
    ⟨Tensor.mulScalar x.coords 10.0⟩
  let y : PoincareBall 3 .Float64 (.CPU) :=
    DifferentiableManifold.retract x tangent
  LeanTest.assertTrue (Tensor.l2Norm y.coords < 1.0)
    "Poincare retraction must stay inside the ball"
  LeanTest.assertTrue (PoincareBall.conformalFactor y > 0.0)
    "Conformal factor must be positive inside the ball"

private def assertValid {σ : StaticSpec} (t : Tensor σ) : IO Unit := do
  LeanTest.assertTrue (t.actualSpec == σ.toTensorSpec && t.runtimeDevice == σ.device)

example (_x : Oblique 2 3) (_v : Tensor { shape := #[3, 2], dtype := .Float32, device := .CPU }) : True := by
  fail_if_success
    have _ := ObliqueTangent.project _x _v
  trivial

example (_x : SymmetricPositiveDefinite 2 .Float64 (.CPU)) : True := by
  fail_if_success
    have _wrongDtype : SymmetricPositiveDefinite 2 := _x
  fail_if_success
    have _wrongShape : SymmetricPositiveDefinite 3 .Float64 (.CPU) := _x
  trivial

example (_x : PSDFixedRank 2 3) : True := by
  fail_if_success
    have _wrongFactorShape : PSDFixedRank 3 2 := _x
  trivial

@[test]
def testIndexedColumnAndRowTangents : IO Unit := do
  let row : Tensor ⟨#[1, 3], .Float64, .CPU⟩ := Tensor.onesLike (Tensor.zerosFor _)
  let input := Tensor.cat row (Tensor.mulScalar row 2.0) 0
  let first : Tensor ⟨#[2, 1], .Float64, .CPU⟩ := Tensor.onesLike (Tensor.zerosFor _)
  let rest : Tensor ⟨#[2, 2], .Float64, .CPU⟩ := Tensor.zerosFor _
  let direction := Tensor.cat first rest 1
  let columns := Oblique.project 2 3 input
  let columnTangent := ObliqueTangent.project columns direction
  assertValid columnTangent.vec
  let columnDots := Tensor.sumDim (Mul.mul columns.matrix columnTangent.vec) 0 true
  LeanTest.assertTrue (Tensor.frobeniusNorm columnDots < 1e-10)
    "Oblique tangent must be orthogonal to each column"
  let moved : Oblique 2 3 .Float64 (.CPU) :=
    DifferentiableManifold.retract columns columnTangent
  let norms := Tensor.diag (Tensor.mm (Tensor.transpose2d moved.matrix) moved.matrix)
  LeanTest.assertTrue (Tensor.l2Norm (Sub.sub norms (Tensor.onesLike norms)) < 1e-10)
    "Oblique retraction must restore column unit norms"
  let rows := Elliptope.project 2 3 input
  let rowTangent := ElliptopeTangent.project rows direction
  assertValid rowTangent.vec
  let rowDots := Tensor.sumDim (Mul.mul rows.factor rowTangent.vec) 1 true
  LeanTest.assertTrue (Tensor.frobeniusNorm rowDots < 1e-10)
    "Elliptope tangent must be orthogonal to each row"
  let movedRows : Elliptope 2 3 .Float64 (.CPU) :=
    DifferentiableManifold.retract rows rowTangent
  let rowNorms := Tensor.rowNorms movedRows.factor
  LeanTest.assertTrue (Tensor.l2Norm (Sub.sub rowNorms (Tensor.onesLike rowNorms)) < 1e-10)
    "Elliptope retraction must restore row unit norms"

@[test]
def testIndexedPositiveMetricAndRetraction : IO Unit := do
  let ones : Tensor ⟨#[2, 3], .Float64, .CPU⟩ := Tensor.onesLike (Tensor.zerosFor _)
  let x := Positive.project 2 3 (Tensor.mulScalar ones 2.0)
  let g : PositiveTangent 2 3 .Float64 (.CPU) := ⟨ones⟩
  let sharp : PositiveTangent 2 3 .Float64 (.CPU) :=
    DifferentiableManifold.sharp (x := x) g
  let flat : PositiveTangent 2 3 .Float64 (.CPU) :=
    DifferentiableManifold.flat (x := x) sharp
  LeanTest.assertTrue (Tensor.frobeniusNorm (Sub.sub flat.vec g.vec) < 1e-10)
    "Positive metric maps should invert each other within regularization error"
  let step : PositiveTangent 2 3 .Float64 (.CPU) :=
    ⟨Tensor.mulScalar ones (-1.0)⟩
  let y : Positive 2 3 .Float64 (.CPU) := DifferentiableManifold.retract x step
  assertValid y.matrix
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub y.matrix (Tensor.mulScalar ones 1.25)) < 1e-10)
    "Positive retraction should include the quadratic correction"
  let clamped := Positive.project 2 3 step.vec
  assertValid clamped.matrix
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub clamped.matrix (Tensor.mulScalar ones 1e-6)) < 1e-10)
    "Negative entries must clamp to the positive floor without changing dtype"

@[test]
def testIndexedSPDMatrixFunctions : IO Unit := do
  let zero : Tensor ⟨#[2, 2], .Float64, .CPU⟩ := Tensor.zerosFor _
  let identity := Tensor.matrixExp zero
  let x := SymmetricPositiveDefinite.project 2
    (Tensor.mulScalar (Tensor.onesLike zero) 0.1)
  assertValid x.matrix
  let inverseProduct := Tensor.mm (← IO.ofExcept (Tensor.inv? x.matrix)) x.matrix
  LeanTest.assertTrue (Tensor.frobeniusNorm (Sub.sub inverseProduct identity) < 1e-10)
    "Typed inverse should recover the identity"
  let roundtrip := Tensor.matrixExp (← IO.ofExcept (Tensor.matrixLog? x.matrix))
  LeanTest.assertTrue (Tensor.frobeniusNorm (Sub.sub roundtrip x.matrix) < 1e-10)
    "Real SPD logarithm/exponential should roundtrip"
  let diagonal (a b : Float) : Tensor ⟨#[2, 2], .Float64, .CPU⟩ :=
    ((Tensor.fromFloatArray #[a, 0, 0, b]).reshape #[2, 2]).castDType .Float64
  let distance ← IO.ofExcept (SymmetricPositiveDefinite.distance?
    (SymmetricPositiveDefinite.project 2 (diagonal 1 2)) (SymmetricPositiveDefinite.project 2 (diagonal 3 5)))
  LeanTest.assertTrue (Float.abs (distance - Float.sqrt 13) < 1e-8)
    s!"exp(diag(1, 2)) and exp(diag(3, 5)) are ‖diag(2, 3)‖ apart, got {distance}"
  let tangent := SPDTangent.project x (Tensor.mulScalar identity 0.1)
  let y : SymmetricPositiveDefinite 2 .Float64 (.CPU) :=
    DifferentiableManifold.retract x tangent
  assertValid y.matrix
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub y.matrix (Tensor.transpose2d y.matrix)) < 1e-10)
    "SPD retraction must stay symmetric"
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub y.matrix (Tensor.mulScalar x.matrix (Float.exp 0.1))) < 1e-10)
    "Retracting along 0.1·I scales the point by e^0.1"
  let z : SymmetricPositiveDefinite 2 .Float64 (.CPU) := DifferentiableManifold.retract y tangent
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub z.matrix (Tensor.mulScalar x.matrix (Float.exp 0.2))) < 1e-10)
    "A second retraction starts from the first one's result"

@[test]
def testGrassmannLogPrincipalAngle : IO Unit := do
  let angle : Float := 0.5
  let frame (values : Array Float) (h : values.size = 6 := by rfl) : Tensor ⟨#[3, 2], .Float64, .CPU⟩ :=
    (Tensor.fromFloatArrayShaped values #[3, 2] h).castDType .Float64
  let x := Grassmann.project 3 2 (frame #[1, 0, 0, 1, 0, 0])
  let y := Grassmann.project 3 2 (frame #[1, 0, 0, Float.cos angle, 0, Float.sin angle])
  let tangent ← IO.ofExcept (Grassmann.log? x y)
  -- `T·Xᵀ` does not depend on which orthonormal basis represents the subspace.
  let lifted := Tensor.mm tangent.vec (Tensor.transpose2d x.matrix)
  let expected := Tensor.mm (frame #[0, 0, 0, 0, 0, angle]) (Tensor.transpose2d (frame #[1, 0, 0, 1, 0, 0]))
  let error := Tensor.frobeniusNorm (Sub.sub lifted expected)
  LeanTest.assertTrue (error < 1e-6)
    s!"The log of a plane rotated by {angle} about e₁ is {angle}·e₃ in the second column, error {error}"

@[test]
def testHyperbolicExpFollowsGeodesicAtAnyLength : IO Unit := do
  let origin : Hyperbolic 2 .Float64 .CPU := Hyperbolic.origin 2
  let direction (length : Float) : HyperbolicTangent 2 .Float64 .CPU :=
    ⟨(Tensor.fromFloatArrayShaped #[length, 0, 0] #[3] (by rfl)).castDType .Float64⟩
  let expected (length : Float) : Tensor ⟨#[3], .Float64, .CPU⟩ :=
    (Tensor.fromFloatArrayShaped #[Float.sinh length, 0, Float.cosh length] #[3] (by rfl)).castDType .Float64
  -- A step longer than one, and the zero step, where `sinh t / t` is a limit.
  for length in [3.0, 0.0] do
    let y : Hyperbolic 2 .Float64 .CPU := DifferentiableManifold.exp origin (direction length)
    let error := Tensor.l2Norm (Sub.sub y.coords (expected length))
    LeanTest.assertTrue (error < 1e-5) s!"exp from the origin along e₁ by {length}: error {error}"
  let z : Hyperbolic 2 .Float64 .CPU := DifferentiableManifold.retract origin (direction 3.0)
  let inner := Hyperbolic.minkowskiInner z.coords z.coords
  LeanTest.assertTrue (Float.abs (inner + 1.0) < 1e-9)
    s!"A long retraction stays on the hyperboloid, got <z,z>_L = {inner}"

@[test]
def testIndexedPSDFactorShapeAndUpdate : IO Unit := do
  let ones : Tensor ⟨#[2, 3], .Float64, .CPU⟩ := Tensor.onesLike (Tensor.zerosFor _)
  let x : PSDFixedRank 2 3 .Float64 (.CPU) := ⟨ones⟩
  let ambient : Tensor ⟨#[2, 2], .Float64, .CPU⟩ := x.toPSD
  assertValid ambient
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub ambient (Tensor.mulScalar (Tensor.onesLike ambient) 3.0)) < 1e-10)
    "PSD factor must produce the correctly shaped Gram matrix"
  let tangent : PSDFixedRankTangent 2 3 .Float64 (.CPU) :=
    ⟨Tensor.mulScalar ones 0.5⟩
  let y : PSDFixedRank 2 3 .Float64 (.CPU) := DifferentiableManifold.retract x tangent
  assertValid y.factor
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub y.toPSD (Tensor.mulScalar (Tensor.onesLike ambient) 6.75)) < 1e-10)
    "PSD update must retain its factor dimensions and produce the expected Gram matrix"

example (_a : Tensor { shape := #[2, 3], dtype := .Float32, device := .CPU }) : True := by
  fail_if_success
    have _ := FixedRank.project? 2 3 4 _a
  fail_if_success
    have _ := Tensor.slice _a 2 0 1
  fail_if_success
    have _ := Tensor.slice _a 1 2 2
  fail_if_success
    have _ := Tensor.slice _a 1 18446744073709551615 1
  trivial

@[test]
def testIndexedFixedRankSlicingAndUpdate : IO Unit := do
  let ones : Tensor ⟨#[2, 3], .Float64, .CPU⟩ := Tensor.onesLike (Tensor.zerosFor _)
  let input := Tensor.mulScalar ones 2.0
  let x ← IO.ofExcept (FixedRank.project? 2 3 1 input)
  assertValid x.toMatrix
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub x.toMatrix input) < 1e-10)
    "A rank-one matrix is its own rank-one projection"
  let tangent : FixedRankTangent 2 3 1 .Float64 (.CPU) := FixedRankTangent.ofMatrixGradient x ones
  let y : FixedRank 2 3 1 .Float64 (.CPU) :=
    DifferentiableManifold.retract x tangent
  assertValid y.toMatrix
  let expected := Tensor.mm (Add.add x.left tangent.left) (Tensor.transpose2d (Add.add x.right tangent.right))
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub y.toMatrix expected) < 1e-10)
    "Retraction adds the tangent to each factor"
  let empty ← IO.ofExcept (FixedRank.project? 2 3 0 input)
  assertValid empty.toMatrix
  LeanTest.assertEqual (Tensor.frobeniusNorm empty.toMatrix) 0.0
    "Zero-rank approximation must produce the full-shaped zero matrix"
  let endpoint : Tensor ⟨#[2, 0], .Float64, .CPU⟩ := Tensor.slice input 1 3 0
  assertValid endpoint
  let interior : Tensor ⟨#[2, 2], .Float64, .CPU⟩ := Tensor.slice input 1 1 2
  assertValid interior
  LeanTest.assertTrue
    (Tensor.frobeniusNorm (Sub.sub interior (Tensor.mulScalar (Tensor.onesLike interior) 2.0)) < 1e-10)
    "Nonzero-start exact slice should preserve values and metadata"

end Tests.AdditionalManifolds
