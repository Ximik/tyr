/-
  Tyr/Lib/Experts.lean

  Banks of gated feed-forward experts and their application to routed tokens.
-/
import Tyr.Core.Typed.Experts

namespace Tyr.Experts

variable {device : Device}

/-- `experts` gated feed-forward experts: expert `e` maps `x` to
`down[e] (act (gate[e] x) * up[e] x)`. -/
structure GatedExperts (experts hidden inter : Nat) (dtype : DType) (device : Device) where
  gate : Tensor ⟨#[experts, inter, hidden], dtype, device⟩
  up : Tensor ⟨#[experts, inter, hidden], dtype, device⟩
  down : Tensor ⟨#[experts, hidden, inter], dtype, device⟩

namespace GatedExperts

/-- The experts of a bank whose rows `[0, inter)` are the gate projections and
rows `[inter, 2 * inter)` the up projections. -/
def ofFused {experts hidden inter : Nat} {dtype : DType}
    (gateUp : Tensor ⟨#[experts, 2 * inter, hidden], dtype, device⟩)
    (down : Tensor ⟨#[experts, hidden, inter], dtype, device⟩) :
    GatedExperts experts hidden inter dtype device :=
  { gate := gateUp.slice 1 0 inter, up := gateUp.slice 1 inter inter, down }

/-- Token `t` through experts `ids[t, j]`, weighted by `weights[t, j]` and summed
over `j` in Float32; the result in the experts' dtype. -/
def forward {experts hidden inter tokens k : Nat} {dtype wd : DType}
    [DType.RealFloating dtype] [DType.RealFloating wd] [NeZero inter]
    (m : GatedExperts experts hidden inter dtype device) (activation : GatedActivation)
    (x : Tensor ⟨#[tokens, hidden], dtype, device⟩)
    (ids : Indices #[tokens, k] experts device) (weights : Tensor ⟨#[tokens, k], wd, device⟩) :
    Tensor ⟨#[tokens, hidden], dtype, device⟩ :=
  Tensor.gatedExperts x m.gate m.up m.down ids weights activation

end GatedExperts

end Tyr.Experts
