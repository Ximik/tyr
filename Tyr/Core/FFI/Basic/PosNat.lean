import Lean.Data.Json

/-!
# Tyr.Core.FFI.Basic.PosNat

`PosNat`, a positive count. Literals, JSON decoding and string parsing all
reject zero, so a `PosNat` never needs a clamp where it is used. `Option PosNat`
is the optional form; aliases such as `TopK` and `StepInterval` document what
its `none` means.
-/

namespace Tyr

/-- A positive count. -/
abbrev PosNat := { n : Nat // 0 < n }

namespace PosNat

instance : OfNat PosNat (n + 1) := ⟨⟨n + 1, Nat.succ_pos n⟩⟩

instance (p : PosNat) : NeZero p.val := ⟨Nat.pos_iff_ne_zero.mp p.property⟩

instance : OfNat (Option PosNat) (n + 1) := ⟨some ⟨n + 1, Nat.succ_pos n⟩⟩

instance : Lean.ToJson PosNat := ⟨fun n => Lean.toJson n.val⟩

instance : Lean.FromJson PosNat where
  fromJson? json := do
    let n ← Lean.fromJson? (α := Nat) json
    if h : 0 < n then pure ⟨n, h⟩ else throw "expected a positive count, got 0"

/-- The count, or the word `none`; the inverse of `parseOrNone?`. -/
def renderOrNone : Option PosNat → String
  | none => "none"
  | some n => toString n.val

/-- A positive count, or `none` for the word `none`. -/
def parseOrNone? (s : String) : Option (Option PosNat) :=
  if s == "none" then
    some none
  else
    match s.toNat? with
    | some (n + 1) => some (some ⟨n + 1, Nat.succ_pos n⟩)
    | _ => none

end PosNat

/-- Steps between events; `none` never fires. -/
abbrev StepInterval := Option PosNat

def StepInterval.fires (interval : StepInterval) (step : Nat) : Bool :=
  match interval with
  | none => false
  | some n => step % n.val == 0

end Tyr
