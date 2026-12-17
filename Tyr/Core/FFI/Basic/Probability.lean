import Lean.Data.Json

/-!
# Tyr.Core.FFI.Basic.Probability

`Probability`, a `Float` in `[0, 1]`. Only the functions of this module build
one, each from a value it has checked or that lies in the interval by
construction.
-/

namespace Tyr

/-- A `Float` in `[0, 1]`. -/
structure Probability where
  private mk ::
  val : Float
  deriving Repr, BEq

namespace Probability

def zero : Probability := ⟨0.0⟩

def one : Probability := ⟨1.0⟩

instance : Inhabited Probability := ⟨zero⟩
instance : OfNat Probability 0 := ⟨zero⟩
instance : OfNat Probability 1 := ⟨one⟩

/-- `p` if it lies in `[0, 1]`; NaN does not. -/
def ofFloat? (p : Float) : Option Probability :=
  if 0.0 ≤ p && p ≤ 1.0 then some ⟨p⟩ else none

/-- `numerator / denominator` for `numerator ≤ denominator`. Both are shifted
right by the same amount first, so that a denominator beyond the range of
`Float` does not make the quotient `inf / inf`. -/
def ofRatio (numerator denominator : Nat)
    (_le : numerator ≤ denominator := by first | exact of_decide_eq_true rfl | omega)
    (_pos : 0 < denominator := by first | exact of_decide_eq_true rfl | omega) : Probability :=
  let shift := denominator.log2 - 1000
  ⟨(numerator >>> shift).toFloat / (denominator >>> shift).toFloat⟩

instance : ToString Probability := ⟨fun p => toString p.val⟩

instance : Lean.ToJson Probability := ⟨fun p => Lean.toJson p.val⟩

instance : Lean.FromJson Probability where
  fromJson? json := do
    let p ← Lean.fromJson? (α := Float) json
    match ofFloat? p with
    | some p => pure p
    | none => throw s!"expected a probability in [0, 1], got {p}"

end Probability

end Tyr
