import Tyr.Core.Typed.Ops
import Tyr.Core.FFI.Polar

/-! Newton-Schulz kernels for Muon-style optimizers. -/

namespace Tyr.Tensor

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

/-- `G` over its Frobenius norm, then `numIters` Newton-Schulz steps with
modded-nanogpt's coefficients, of which there are five, for a matrix or a batch
of matrices. -/
def polarExpress {σ : StaticSpec} [DType.RealFloating σ.dtype] (G : Tensor σ) (numIters : Fin 6 := 5)
    (_rank : σ.shape.size = 2 ∨ σ.shape.size = 3 := by first | exact Or.inl rfl | exact Or.inr rfl) :
    Tensor σ :=
  Tensor.ofRaw! (RawTensor.polarExpress! G.raw numIters.val)

/-- nanochat's `zeropower_via_newtonschulz5`: computed and returned in BFloat16;
a tall matrix is orthogonalized transposed and transposed back. -/
def muonOrthogonalize {σ : StaticSpec} [DType.RealFloating σ.dtype] (G : Tensor σ) (numIters : Nat := 5)
    (_rank : 2 ≤ σ.shape.size := by simp) :
    Tensor (σ.withDType .BFloat16) :=
  Tensor.ofRaw! (RawTensor.muonOrthogonalize! G.raw numIters)

/-- Cautious weight decay update: `param - lr * (update + wd * mask * param)`,
where `mask` is one where `update` and `param` have the same sign. -/
def cautiousUpdate {σ : StaticSpec} [DType.RealFloating σ.dtype] (param update : Tensor σ)
    (lr wd : Float) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.cautiousUpdate! param.raw update.raw lr wd)

end Tyr.Tensor
