/-
  Tyr/Lib/Manifolds/Stiefel.lean

  Stiefel manifold St(n, p): n×p matrices with orthonormal columns.
-/
import Tyr.Lib.Manifolds.Basic

namespace Tyr.Manifolds

open Tyr
open DifferentiableManifold

variable {d : DType} {dev : Device} [DType.RealFloating d]

/-! ## Stiefel Manifold St(n, p)

The Stiefel manifold St(n, p) consists of n×p matrices with orthonormal columns:
  St(n, p) = { X ∈ ℝⁿˣᵖ : XᵀX = Iₚ }

Special cases:
- St(n, n) = O(n), the orthogonal group
- St(n, 1) = Sⁿ⁻¹, the unit sphere

The tangent space at X is the horizontal space:
  TₓSt(n,p) = { Z ∈ ℝⁿˣᵖ : XᵀZ + ZᵀX = 0 }
            = { Z : XᵀZ is skew-symmetric }
-/

/-- Stiefel manifold St(n, p): n×p matrices with orthonormal columns.
    Constraint: XᵀX = Iₚ (p×p identity).
    The `tall` witness records that orthonormal p-column frames need n ≥ p. -/
structure Stiefel (n p : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  private mk ::
  /-- The underlying n×p matrix -/
  matrix : Tensor ⟨#[n, p], dtype, device⟩
  /-- Orthonormal p-column frames in ℝⁿ require p ≤ n. -/
  tall : p ≤ n
  /-- A frame has at least one column. -/
  nonempty : 0 < p

namespace Stiefel

/-- Create a Stiefel element from the first p columns of a random matrix via QR.
    Uses QR decomposition of a random n×p matrix. -/
def random (n p : Nat) (h : p ≤ n := by decide) (hp : 0 < p := by decide) : IO (Stiefel n p) := do
  have : NeZero p := ⟨Nat.pos_iff_ne_zero.mp hp⟩
  let mat ← Tensor.randn #[n, p]
  -- QR decomposition gives Q with orthonormal columns
  let (Q, _R) := Tensor.qrReduced mat h
  return ⟨Q, h, hp⟩

/-- Identity element for St(n, n) = O(n) -/
def identity (n : Nat) (hn : 0 < n := by decide) : Stiefel n n d dev :=
  ⟨Tensor.eyeFor d dev, Nat.le_refl _, hn⟩

/-- Project a general matrix to the Stiefel manifold using QR decomposition.
    The Q factor of QR has orthonormal columns. -/
def project (n p : Nat) (mat : Tensor ⟨#[n, p], d, dev⟩)
    (h : p ≤ n := by decide) (hp : 0 < p := by decide) : Stiefel n p d dev :=
  have : NeZero p := ⟨Nat.pos_iff_ne_zero.mp hp⟩
  let (Q, _R) := Tensor.qrReduced mat h
  ⟨Q, h, hp⟩

/-- The point with matrix `mat`, unchanged, if the Frobenius norm of
    `matᵀ·mat - I` is at most `tolerance`. For a matrix that arrives from
    outside, such as a checkpoint. -/
def ofMatrix? (n p : Nat) (mat : Tensor ⟨#[n, p], d, dev⟩) (tolerance : Float)
    (h : p ≤ n := by decide) (hp : 0 < p := by decide) : Except String (Stiefel n p d dev) :=
  let gram := Tensor.mm (Tensor.transpose2d mat) mat
  let deviation := Tensor.frobeniusNorm (Tensor.sub gram (Tensor.eyeFor d dev))
  if deviation ≤ tolerance then .ok ⟨mat, h, hp⟩
  else .error s!"the columns are not orthonormal: ‖XᵀX - I‖ = {deviation}, tolerance {tolerance}"

/-- The same point with its matrix as an independent autograd leaf. -/
def parameter (X : Stiefel n p d dev) : IO (Stiefel n p d dev) := do
  return ⟨← Tensor.parameter X.matrix, X.tall, X.nonempty⟩

end Stiefel

/-- Tangent vector on the Stiefel manifold.
    Z ∈ TₓSt(n,p) satisfies: XᵀZ + ZᵀX = 0 (XᵀZ is skew-symmetric) -/
structure StiefelTangent (n p : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  /-- The tangent vector as an n×p matrix -/
  vec : Tensor ⟨#[n, p], dtype, device⟩

namespace StiefelTangent

/-- Zero tangent vector -/
def zero (n p : Nat) : StiefelTangent n p d dev :=
  ⟨Tensor.zerosFor ⟨#[n, p], d, dev⟩⟩

/-- Add two tangent vectors -/
def add (v w : StiefelTangent n p d dev) : StiefelTangent n p d dev :=
  ⟨Tensor.add v.vec w.vec⟩

/-- Scale a tangent vector -/
def smul (s : Float) (v : StiefelTangent n p d dev) : StiefelTangent n p d dev :=
  ⟨Tensor.mulScalar v.vec s⟩

/-- Project an ambient space vector to the tangent space at X.
    Π_X(Z) = Z - X sym(XᵀZ)
    where sym(A) = (A + Aᵀ)/2 -/
def project (X : Stiefel n p d dev) (Z : Tensor ⟨#[n, p], d, dev⟩) : StiefelTangent n p d dev :=
  -- X^T @ Z : [p, p]
  let XtZ := Tensor.mm (Tensor.transpose2d X.matrix) Z
  -- sym(X^T Z) = (X^T Z + (X^T Z)^T) / 2
  let sym := Tensor.mulScalar (Tensor.add XtZ (Tensor.transpose2d XtZ)) 0.5
  -- Z - X @ sym(X^T Z)
  ⟨Tensor.sub Z (Tensor.mm X.matrix sym)⟩

end StiefelTangent

/-- Stiefel manifold as a DifferentiableManifold.
    Uses QR retraction: R(X, Z) = qr(X + Z).Q -/
instance stiefelManifold (n p : Nat) : DifferentiableManifold (Stiefel n p d dev) where
  Tangent _ := StiefelTangent n p d dev
  Cotangent _ := StiefelTangent n p d dev
  zeroTangent x := ⟨Tensor.zerosLike x.matrix⟩
  zeroCotangent x := ⟨Tensor.zerosLike x.matrix⟩
  addTangent v w := StiefelTangent.add v w
  addCotangent v w := StiefelTangent.add v w
  scaleTangent s v := StiefelTangent.smul s v
  sharp := id
  flat := id
  exp X Z :=
    -- QR retraction: R(X, Z) = qr(X + Z).Q
    have : NeZero p := ⟨Nat.pos_iff_ne_zero.mp X.nonempty⟩
    let (Q, _R) := Tensor.qrReduced (Tensor.add X.matrix Z.vec) X.tall
    ⟨Q, X.tall, X.nonempty⟩

end Tyr.Manifolds
