import Tyr.Core.FFI.Basic

/-! Native Newton-Schulz kernels for Muon-style optimizers. -/

namespace Tyr.RawTensor

/-- `A @ Aᵀ` for a matrix `[rows, cols]` or a batch `[batch, rows, cols]`. -/
@[extern "lean_torch_xxt"]
opaque xxt! (A : @& RawTensor) : RawTensor

/-- `beta * A + alpha * (A @ Aᵀ)` for a square matrix or a batch of them. -/
@[extern "lean_torch_ba_plus_cAA"]
opaque baPlusCaa! (A : @& RawTensor) (alpha beta : Float) : RawTensor

/-- `a*X + b*X@X.T@X + c*X@X.T@X@X.T@X` for a matrix or a batch of matrices. -/
@[extern "lean_torch_newton_schulz_step"]
opaque newtonSchulzStep! (X : @& RawTensor) (a b c : Float) : RawTensor

/-- Polar Express: `G` over its Frobenius norm, then `numIters` Newton-Schulz
steps with modded-nanogpt's coefficients, at most five. -/
@[extern "lean_torch_polar_express"]
opaque polarExpress! (G : @& RawTensor) (numIters : @& Nat) : RawTensor

/-- nanochat's `zeropower_via_newtonschulz5`, in BFloat16: a tall matrix is
orthogonalized transposed and transposed back. -/
@[extern "lean_torch_muon_orthogonalize"]
opaque muonOrthogonalize! (G : @& RawTensor) (numIters : @& Nat) : RawTensor

/-- `param - lr * (update + wd * mask * param)`, where `mask` is one where
`update` and `param` have the same sign. -/
@[extern "lean_torch_cautious_update"]
opaque cautiousUpdate! (param update : @& RawTensor) (lr wd : Float) : RawTensor

end Tyr.RawTensor
