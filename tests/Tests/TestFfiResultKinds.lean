import Tools.FfiResultKind

/-! `resultKind` decides which native definitions `check_ffi_recovery.py` holds
to the exception-guard convention; an export it calls `pure` is not checked. -/

namespace Tests.FfiResultKinds

open Lean Elab Command

def Aliased := IO Unit
abbrev Checked (α : Type) := Except String α

private def kindOf (type : Term) : CommandElabM String := do
  let type ← liftTermElabM do instantiateMVars (← Term.elabType type)
  return match resultKind (← getEnv) type with
    | .ok kind => kind
    | .error _ => "rejected"

#eval show CommandElabM Unit from do
  let cases : List (Term × String) := [
    (← `(Nat → IO Unit), "IO"),
    (← `(Nat → Aliased), "IO"),
    (← `(Nat → Checked Nat), "Except"),
    (← `((IO Unit → Nat) → Nat), "pure"),
    (← `({α : Type} → [Nonempty α] → String → α), "NoReturn"),
    (← `(Except Nat Nat), "rejected"),
    (← `(EIO String Unit), "rejected")]
  for (type, expected) in cases do
    let kind ← kindOf type
    unless kind == expected do
      throwError "{type}: {kind}, expected {expected}"

end Tests.FfiResultKinds
