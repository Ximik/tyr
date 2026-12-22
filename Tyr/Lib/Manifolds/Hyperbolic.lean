/-
  Tyr/Lib/Manifolds/Hyperbolic.lean

  Hyperbolic manifold H^n in the hyperboloid model.
-/
import Tyr.Lib.Manifolds.Basic

namespace Tyr.Manifolds

open Tyr
open DifferentiableManifold

variable {d : DType} {dev : Device} [DType.RealFloating d]

/-! ## Hyperbolic Manifold H^n (hyperboloid model)

We model hyperbolic space as a two-sheeted hyperboloid in Minkowski space:

  H^n = { x in R^{n+1} : <x,x>_L = -1, x_{n+1} > 0 }

where <x,y>_L = sum_{i=1..n} x_i y_i - x_{n+1} y_{n+1}.
-/

/-- Hyperbolic space H^n represented as an (n+1)-vector on the hyperboloid. -/
structure Hyperbolic (n : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  private mk ::
  /-- Ambient coordinates in R^{n+1} -/
  coords : Tensor ⟨#[n + 1], dtype, device⟩

namespace Hyperbolic

/-- Spatial mask [1, …, 1, 0] selecting the spatial coordinates. -/
def spatialMask (n : Nat) : Tensor ⟨#[n + 1], d, dev⟩ :=
  Tensor.cat (Tensor.onesFor ⟨#[n], d, dev⟩) (Tensor.zerosFor ⟨#[1], d, dev⟩) 0

/-- Minkowski signature vector [1, …, 1, -1] of the ambient space. -/
def signatureVec (n : Nat) : Tensor ⟨#[n + 1], d, dev⟩ :=
  Tensor.cat (Tensor.onesFor ⟨#[n], d, dev⟩)
    (Tensor.mulScalar (Tensor.onesFor ⟨#[1], d, dev⟩) (-1.0)) 0

/-- Minkowski inner product (signature (n,1)) as Float. -/
def minkowskiInner (x y : Tensor ⟨#[n + 1], d, dev⟩) : Float :=
  Tensor.item (Tensor.sumAll (Tensor.mul (Tensor.mul x y) (signatureVec (d := d) n)))

/-- Project an ambient vector to the hyperboloid (future sheet).
    Keeps the spatial part and recomputes the time coordinate. -/
def project (n : Nat) (v : Tensor ⟨#[n + 1], d, dev⟩) : Hyperbolic n d dev :=
  let spatial := Tensor.mul v (spatialMask (d := d) n)
  let spatialSq := Tensor.item (Tensor.sumAll (Tensor.mul spatial spatial))
  let t := Float.sqrt (spatialSq + 1.0)
  let tVec := Tensor.mulScalar (Tensor.onesFor ⟨#[1], d, dev⟩) t
  let timeVec := Tensor.cat (Tensor.zerosFor ⟨#[n], d, dev⟩) tVec 0
  ⟨Tensor.add spatial timeVec⟩

/-- Random point on H^n via random spatial coordinates and derived time coord. -/
def random (n : Nat) : IO (Hyperbolic n) := do
  let spatial ← Tensor.randn #[n]
  let spatialSq := Tensor.item (Tensor.sumAll (Mul.mul spatial spatial))
  let t := Float.sqrt (spatialSq + 1.0)
  let tVec := Tensor.mulScalar (Tensor.onesFor ⟨#[1], .Float32, .CPU⟩) t
  return ⟨Tensor.cat spatial tVec 0⟩

/-- Origin point (0, ..., 0, 1). -/
def origin (n : Nat) : Hyperbolic n d dev :=
  ⟨Tensor.cat (Tensor.zerosFor ⟨#[n], d, dev⟩) (Tensor.onesFor ⟨#[1], d, dev⟩) 0⟩

/-- The point with coordinates `v`, unchanged, if `⟨v,v⟩_L` is within
    `tolerance` of `-1` and `v` is on the future sheet. For coordinates that
    arrive from outside, such as a checkpoint. -/
def ofCoords? (n : Nat) (v : Tensor ⟨#[n + 1], d, dev⟩) (tolerance : Float) :
    Except String (Hyperbolic n d dev) :=
  let deviation := Float.abs (minkowskiInner v v + 1.0)
  let time := -minkowskiInner v (origin n).coords
  if deviation ≤ tolerance && time > 0.0 then .ok ⟨v⟩
  else .error s!"the vector is not on the future sheet of the hyperboloid: ⟨x,x⟩_L + 1 = {deviation}, tolerance {tolerance}, time coordinate {time}"

/-- The same point with its coordinates as an independent autograd leaf. -/
def parameter (x : Hyperbolic n d dev) : IO (Hyperbolic n d dev) := do
  return ⟨← Tensor.parameter x.coords⟩

end Hyperbolic

/-- Tangent vector on H^n, represented in ambient coordinates. -/
structure HyperbolicTangent (n : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  /-- Tangent vector in R^{n+1} -/
  vec : Tensor ⟨#[n + 1], dtype, device⟩

namespace HyperbolicTangent

/-- Zero tangent vector. -/
def zero (n : Nat) : HyperbolicTangent n d dev :=
  ⟨Tensor.zerosFor ⟨#[n + 1], d, dev⟩⟩

/-- Add two tangent vectors. -/
def add (v w : HyperbolicTangent n d dev) : HyperbolicTangent n d dev :=
  ⟨Tensor.add v.vec w.vec⟩

/-- Scale a tangent vector. -/
def smul (s : Float) (v : HyperbolicTangent n d dev) : HyperbolicTangent n d dev :=
  ⟨Tensor.mulScalar v.vec s⟩

/-- Project an ambient vector to the tangent space at X (Minkowski-orthogonal). -/
def project (X : Hyperbolic n d dev) (V : Tensor ⟨#[n + 1], d, dev⟩) : HyperbolicTangent n d dev :=
  let alpha := -Hyperbolic.minkowskiInner X.coords V / Hyperbolic.minkowskiInner X.coords X.coords
  ⟨Tensor.add V (Tensor.mulScalar X.coords alpha)⟩

/-- Apply the Minkowski metric (signature (n,1)) to a vector: flips last coord. -/
def applyMetric (v : Tensor ⟨#[n + 1], d, dev⟩) : Tensor ⟨#[n + 1], d, dev⟩ :=
  Tensor.mul v (Hyperbolic.signatureVec (d := d) n)

end HyperbolicTangent

/-- Hyperbolic manifold as a DifferentiableManifold.
    `exp` follows the geodesic: `cosh ‖V‖ · X + sinh ‖V‖ / ‖V‖ · V` in the
    Minkowski norm. `retract` keeps the spatial part of `X + V` and recomputes
    the time coordinate, which agrees with `exp` to first order in `V`. -/
instance hyperbolicManifold (n : Nat) : DifferentiableManifold (Hyperbolic n d dev) where
  Tangent _ := HyperbolicTangent n d dev
  Cotangent _ := HyperbolicTangent n d dev
  zeroTangent x := ⟨Tensor.zerosLike x.coords⟩
  zeroCotangent x := ⟨Tensor.zerosLike x.coords⟩
  addTangent v w := HyperbolicTangent.add v w
  addCotangent v w := HyperbolicTangent.add v w
  scaleTangent s v := HyperbolicTangent.smul s v
  sharp v := ⟨HyperbolicTangent.applyMetric v.vec⟩
  flat v := ⟨HyperbolicTangent.applyMetric v.vec⟩
  exp X V :=
    let square := Hyperbolic.minkowskiInner V.vec V.vec
    -- Rounding can make the square of a tangent vector negative.
    let norm := if square < 0.0 then 0.0 else Float.sqrt square
    -- `sinh t / t` at `t = 0` is its limit.
    let ratio := if norm == 0.0 then 1.0 else Float.sinh norm / norm
    ⟨Tensor.add (Tensor.mulScalar X.coords (Float.cosh norm)) (Tensor.mulScalar V.vec ratio)⟩
  retract X V :=
    Hyperbolic.project n (Tensor.add X.coords V.vec)

end Tyr.Manifolds
