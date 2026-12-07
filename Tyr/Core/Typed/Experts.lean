/-
  Tyr/Core/Typed/Experts.lean

  Gated feed-forward experts applied to routed tokens.
-/
import Tyr.Core.Typed.Indices

namespace Tyr.Tensor

/-- `out[t] = Σ_j weights[t, j] · down[e] (activation (gate[e] x[t]) * up[e] x[t])`
with `e = ids[t, j]`: each expert output in `d`, the weighted sum over `j` in
Float32, the result in `d`. -/
def gatedExperts {tokens k experts hidden inter : Nat} {d wd : DType} {dev : Device}
    [DType.RealFloating d] [DType.RealFloating wd] [NeZero inter]
    (x : Tensor ⟨#[tokens, hidden], d, dev⟩)
    (gate up : Tensor ⟨#[experts, inter, hidden], d, dev⟩)
    (down : Tensor ⟨#[experts, hidden, inter], d, dev⟩)
    (ids : Indices #[tokens, k] experts dev) (weights : Tensor ⟨#[tokens, k], wd, dev⟩)
    (activation : GatedActivation) : Tensor ⟨#[tokens, hidden], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.gatedExperts! x.raw gate.raw up.raw down.raw ids.toTensor.raw weights.raw activation)

end Tyr.Tensor
