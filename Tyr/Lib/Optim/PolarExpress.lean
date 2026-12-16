/-
  Tyr/Lib/Optim/PolarExpress.lean

  Polar Express orthogonalization for Muon/NorMuon optimizers.
  Implements the Newton-Schulz iteration for matrix sign approximation.

  Based on modded-nanogpt's Polar Express implementation:
  - Uses precomputed coefficients for numerical stability
  - Supports batched and unbatched matrices
  - Handles tall vs wide matrices differently
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.FFI.Polar

namespace Tyr.Optim.PolarExpress

open Tyr

/-- Configuration for Polar Express -/
structure Config where
  /-- Number of Newton-Schulz iterations (typically 5) -/
  numIters : Nat := 5
  /-- Whether to use split baddbmm for memory efficiency (advanced) -/
  splitBaddbmm : Bool := false
  deriving Repr

/-- Apply Polar Express orthogonalization to a gradient matrix.

    This approximates the matrix sign function via Newton-Schulz iterations,
    effectively orthogonalizing the gradient for more stable optimization.

    For a matrix G:
    1. Normalize: X = G / ||G||_F
    2. Iterate: X = a*X + b*X@X.T@X + c*X@X.T@X@X.T@X
    3. Return orthogonalized X

    Args:
    - G: Gradient matrix [batch?, m, n]
    - cfg: Configuration with numIters

    Returns: Orthogonalized gradient of the same spec
-/
def apply {σ : StaticSpec} [DType.RealFloating σ.dtype] (G : Tensor σ) (cfg : Config := {})
    (_rank : σ.shape.size = 2 ∨ σ.shape.size = 3 := by first | exact Or.inl rfl | exact Or.inr rfl) :
    Tensor σ :=
  Tensor.ofRaw! (RawTensor.polarExpress! G.raw cfg.numIters)

/-- Muon-style orthogonalization that handles tall vs wide matrices.

    For [out, in] gradient:
    - If out > in: orthogonalize along rows (G.T is used, then result transposed back)
    - If out <= in: orthogonalize directly

    This ensures the orthogonalization is always applied to the "short" dimension.
-/
def muonOrthogonalize {σ : StaticSpec} [DType.RealFloating σ.dtype] (G : Tensor σ) (numIters : Nat := 5)
    (_rank : 2 ≤ σ.shape.size := by simp) :
    Tensor (σ.withDType .BFloat16) :=
  Tensor.ofRaw! (RawTensor.muonOrthogonalize! G.raw numIters)

/-- `A @ Aᵀ`. -/
def xxt {m n : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (A : Tensor ⟨#[m, n], d, dev⟩) : Tensor ⟨#[m, m], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.xxt! A.raw)

/-- `beta * A + alpha * (A @ Aᵀ)`. -/
def baPlusCaa {n : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (A : Tensor ⟨#[n, n], d, dev⟩) (alpha beta : Float) : Tensor ⟨#[n, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.baPlusCaa! A.raw alpha beta)

/-- One Newton-Schulz step `a*X + b*X@X.T@X + c*X@X.T@X@X.T@X` for a matrix or a
batch of matrices. -/
def newtonSchulzStep {σ : StaticSpec} [DType.RealFloating σ.dtype] (X : Tensor σ) (a b c : Float)
    (_rank : σ.shape.size = 2 ∨ σ.shape.size = 3 := by first | exact Or.inl rfl | exact Or.inr rfl) :
    Tensor σ :=
  Tensor.ofRaw! (RawTensor.newtonSchulzStep! X.raw a b c)

/-! ## nanochat's orthogonalization -/

/-- `(a, b, c)` of each Polar Express iteration: `polar_express_coeffs` of
nanochat's `nanochat/optim.py`. -/
def coefficients : Array (Float × Float × Float) := #[
  (8.156554524902461, -22.48329292557795, 15.878769915207462),
  (4.042929935166739, -2.808917465908714, 0.5000178451051316),
  (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
  (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
  (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)]

/-- The first `steps` iterations of `coefficients` on `g` in dtype `x`, after
rescaling each row to the mean row norm (MuonEq) and dividing by 1.01 times the
norm plus 1e-6. -/
def orthogonalize {m n : Nat} {x : DType} {dev : Device}
    [DType.RealFloating x] [DType.Promotes x x x] [DType.ScalarPromotes x .Float32 x]
    (g : Tensor ⟨#[m, n], .Float32, dev⟩) (steps : Nat) : Tensor ⟨#[m, n], .Float32, dev⟩ :=
  let X := Tensor.castDType g x
  let Xf := X.toFloat32
  let target := Tensor.divScalar (Tensor.matrixNorm Xf) (Float.sqrt m.toFloat)
  let rowNorm : Tensor ⟨#[m, 1], .Float32, dev⟩ :=
    Tensor.clampMin ((Tensor.rowNorms Xf).reshape #[m, 1]) 1e-6
  let scaleRows : Tensor ⟨#[m, 1], .Float32, dev⟩ := Tensor.div (target.broadcastTo #[m, 1]) rowNorm
  let X := X * (Tensor.castDType scaleRows x).broadcastTo #[m, n]
  let norm : Tensor ⟨#[1, 1], x, dev⟩ := by simpa using Tensor.matrixNorm X
  let norm := Tensor.addScalar (Tensor.mulScalar norm 1.01) 1e-6
  let X : Tensor ⟨#[m, n], x, dev⟩ := by simpa using Tensor.div X (norm.broadcastTo #[m, n])
  let X := (coefficients.extract 0 steps).foldl (init := X) fun X (a, b, c) =>
    if n < m then
      let A := Tensor.mm (Tensor.transpose2d X) X
      let B := Tensor.mulScalar A b + Tensor.mulScalar (Tensor.mm A A) c
      Tensor.mulScalar X a + Tensor.mm X B
    else
      let A := Tensor.mm X (Tensor.transpose2d X)
      let B := Tensor.mulScalar A b + Tensor.mulScalar (Tensor.mm A A) c
      Tensor.mulScalar X a + Tensor.mm B X
  X.toFloat32

end Tyr.Optim.PolarExpress
