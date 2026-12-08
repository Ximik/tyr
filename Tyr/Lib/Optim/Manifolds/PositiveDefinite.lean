import Tyr.Lib.Optim.Manifolds.Basic

namespace Tyr.Optim.Manifolds

open Tyr
open DifferentiableManifold

variable {d : DType} {dev : Device} [DType.RealFloating d]

/-- Symmetric positive definite manifold SPD(n). -/
structure SymmetricPositiveDefinite (n : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  private mk ::
  matrix : Tensor ⟨#[n, n], dtype, device⟩
  /-- A symmetric matrix whose exponential is `matrix`. -/
  log : Tensor ⟨#[n, n], dtype, device⟩

namespace SymmetricPositiveDefinite

private def symm {n : Nat} (A : Tensor ⟨#[n, n], d, dev⟩) : Tensor ⟨#[n, n], d, dev⟩ :=
  Tensor.mulScalar (Tensor.add A (Tensor.transpose2d A)) 0.5

/-- Project ambient matrix to SPD via `exp(sym(A))`. -/
def project (n : Nat) (A : Tensor ⟨#[n, n], d, dev⟩) : SymmetricPositiveDefinite n d dev :=
  let log := symm A
  ⟨Tensor.matrixExp log, log⟩

/-- Random SPD point using exponential parameterization. -/
def random (n : Nat) : IO (SymmetricPositiveDefinite n) := do
  let A ← Tensor.randn #[n, n]
  pure (project n A)

/-- Affine-invariant inspired distance proxy using `log(inv(A) B)`; fails where
    that logarithm cannot be computed. -/
def distance? [DType.RealFloating d] [NeZero n] (A B : SymmetricPositiveDefinite n d dev) : Except String Float := do
  let rel := Tensor.mm (Tensor.matrixExp (Tensor.mulScalar A.log (-1.0))) B.matrix
  let logRel ← Tensor.matrixLog? rel
  pure (Tensor.frobeniusNorm logRel)

end SymmetricPositiveDefinite

structure SPDTangent (n : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  vec : Tensor ⟨#[n, n], dtype, device⟩

namespace SPDTangent

def zero [DType.ConstantSupported d dev] (n : Nat) : SPDTangent n d dev := ⟨Tensor.zerosFor ⟨#[n, n], d, dev⟩⟩
def add (a b : SPDTangent n d dev) : SPDTangent n d dev := ⟨Tensor.add a.vec b.vec⟩
def smul (s : Float) (v : SPDTangent n d dev) : SPDTangent n d dev := ⟨Tensor.mulScalar v.vec s⟩

def project (x : SymmetricPositiveDefinite n d dev) (V : Tensor ⟨#[n, n], d, dev⟩) : SPDTangent n d dev :=
  let _ := x
  ⟨Tensor.mulScalar (Tensor.add V (Tensor.transpose2d V)) 0.5⟩

end SPDTangent

instance spdManifold (n : Nat) [DType.RealFloating d] :
    DifferentiableManifold (SymmetricPositiveDefinite n d dev) where
  Tangent _ := SPDTangent n d dev
  Cotangent _ := SPDTangent n d dev
  zeroTangent x := ⟨Tensor.zerosLike x.matrix⟩
  zeroCotangent x := ⟨Tensor.zerosLike x.matrix⟩
  addTangent a b := SPDTangent.add a b
  addCotangent a b := SPDTangent.add a b
  scaleTangent s v := SPDTangent.smul s v
  sharp := id
  flat := id
  exp x v := SymmetricPositiveDefinite.project n (Tensor.add x.log v.vec)
  retract x v := SymmetricPositiveDefinite.project n (Tensor.add x.log v.vec)

end Tyr.Optim.Manifolds
