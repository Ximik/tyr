import Tyr.Lib.Optim.Manifolds.Basic

namespace Tyr.Optim.Manifolds

open Tyr
open DifferentiableManifold

variable {d : DType} {dev : Device} [DType.RealFloating d]

/-- `m x n` matrices of rank at most `k`, held as the factors of `left · rightᵀ`.
    Every pair of factors is a point: the product of an `m x k` and a `k x n`
    matrix has rank at most `k`. -/
structure FixedRank (m n k : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  left : Tensor ⟨#[m, k], dtype, device⟩
  right : Tensor ⟨#[n, k], dtype, device⟩

namespace FixedRank

/-- The `m x n` matrix this point represents. -/
def toMatrix (x : FixedRank m n k d dev) : Tensor ⟨#[m, n], d, dev⟩ :=
  Tensor.mm x.left (Tensor.transpose2d x.right)

/-- Leading `k` singular triples of a tall matrix as `(U_k · S_k, V_k)`. -/
private def truncatedSvd? {a b : Nat} (k : Nat) (A : Tensor ⟨#[a, b], d, dev⟩)
    (tall : b ≤ a) (hk : k ≤ b) :
    Except String (Tensor ⟨#[a, k], d, dev⟩ × Tensor ⟨#[b, k], d, dev⟩) := do
  let (U, S, Vh) ← Tensor.svdReduced? A tall
  let Uk : Tensor ⟨#[a, k], d, dev⟩ := Tensor.slice U 1 0 k (by simp) (by simpa using hk)
  let Sk : Tensor ⟨#[k], d.realResult, dev⟩ := Tensor.slice S 0 0 k (by simp) (by simpa using hk)
  let Vhk : Tensor ⟨#[k, b], d, dev⟩ := Tensor.slice Vh 0 0 k (by simp) (by simpa using hk)
  pure (Tensor.mm Uk (Tensor.castLike U (Tensor.diagflat Sk)), Tensor.transpose2d Vhk)

/-- Closest matrix of rank at most `k` in the Frobenius norm, by truncated SVD;
    fails where the SVD does not converge. -/
def project? (m n k : Nat) (A : Tensor ⟨#[m, n], d, dev⟩)
    (h : k ≤ m ∧ k ≤ n := by decide) : Except String (FixedRank m n k d dev) := do
  if tall : n ≤ m then
    let (left, right) ← truncatedSvd? k A tall h.2
    pure ⟨left, right⟩
  else
    let (right, left) ← truncatedSvd? k (Tensor.transpose2d A) (Nat.le_of_lt (Nat.lt_of_not_le tall)) h.1
    pure ⟨left, right⟩

/-- Point with independent standard normal factors. -/
def random (m n k : Nat) : IO (FixedRank m n k) := do
  pure ⟨← Tensor.randn #[m, k], ← Tensor.randn #[n, k]⟩

end FixedRank

/-- Direction in the factors of a `FixedRank` point. -/
structure FixedRankTangent (m n k : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  left : Tensor ⟨#[m, k], dtype, device⟩
  right : Tensor ⟨#[n, k], dtype, device⟩

namespace FixedRankTangent

def zero (m n k : Nat) : FixedRankTangent m n k d dev :=
  ⟨Tensor.zerosFor ⟨#[m, k], d, dev⟩, Tensor.zerosFor ⟨#[n, k], d, dev⟩⟩

def add (a b : FixedRankTangent m n k d dev) : FixedRankTangent m n k d dev :=
  ⟨Tensor.add a.left b.left, Tensor.add a.right b.right⟩

def smul (s : Float) (v : FixedRankTangent m n k d dev) : FixedRankTangent m n k d dev :=
  ⟨Tensor.mulScalar v.left s, Tensor.mulScalar v.right s⟩

/-- Gradient with respect to the factors, from the gradient `G` with respect
    to the represented matrix: `(G · right, Gᵀ · left)`. -/
def ofMatrixGradient (x : FixedRank m n k d dev) (G : Tensor ⟨#[m, n], d, dev⟩) :
    FixedRankTangent m n k d dev :=
  ⟨Tensor.mm G x.right, Tensor.mm (Tensor.transpose2d G) x.left⟩

end FixedRankTangent

/-- The factor space is flat: a step adds to each factor. -/
instance fixedRankManifold (m n k : Nat) : DifferentiableManifold (FixedRank m n k d dev) where
  Tangent _ := FixedRankTangent m n k d dev
  Cotangent _ := FixedRankTangent m n k d dev
  zeroTangent _ := FixedRankTangent.zero m n k
  zeroCotangent _ := FixedRankTangent.zero m n k
  addTangent a b := FixedRankTangent.add a b
  addCotangent a b := FixedRankTangent.add a b
  scaleTangent s v := FixedRankTangent.smul s v
  sharp := id
  flat := id
  exp x v := ⟨Tensor.add x.left v.left, Tensor.add x.right v.right⟩

end Tyr.Optim.Manifolds
