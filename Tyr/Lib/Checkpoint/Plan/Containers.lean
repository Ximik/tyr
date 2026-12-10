import Tyr.Lib.Checkpoint.Plan.Basic
import Tyr.Core.TensorStruct.Indexed

/-! Declarations of containers of results. -/

namespace Tyr.Checkpoint.PlanM

variable {device : Device}

/-- Plan a `Select`: the branch `b` chooses. -/
def select {α β : Type} (b : Bool) (onFalse : PlanM device (Build α)) (onTrue : PlanM device (Build β)) :
    PlanM device (Build (Select α β b)) :=
  match b with
  | false => return Select.ofFalse <$> (← onFalse)
  | true => return Select.ofTrue <$> (← onTrue)

/-- Plan a `Vector`, position by position. -/
def vector {n : Nat} {α : Type} (f : Fin n → PlanM device (Build α)) : PlanM device (Build (Vector α n)) := do
  let builds ← Vector.ofFnM f
  return builds.mapM id

/-- Plan an `Array` of `n` values, position by position. -/
def array {α : Type} (n : Nat) (f : Fin n → PlanM device (Build α)) : PlanM device (Build (Array α)) := do
  let builds ← vector f
  return return (← builds).toArray

/-- Plan a `DVector`, position by position. -/
def dvector {n : Nat} {α : Fin n → Type} (f : (i : Fin n) → PlanM device (Build (α i))) :
    PlanM device (Build (DVector α)) := do
  let builds ← DVector.ofFnM (α := fun i => Build (α i)) f
  return DVector.From.mapM (fun _ b => b) builds

end Tyr.Checkpoint.PlanM
