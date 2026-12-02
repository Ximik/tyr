/-
  Tyr/Lib/Data/TaskClass.lean

  Tasks: datasets of examples read by position, their slices, a seeded
  shuffle, mixtures shuffled once and sequences.
-/
import Tyr.Core.FFI.Basic.PosNat

namespace Tyr.Data.TaskClass

/-- How a task's answers are scored: by comparing the scores of fixed
choices, or by checking a generated text. -/
inductive EvalType where
  | categorical
  | generative
  deriving Repr, BEq

/-- `size` examples, read by position. -/
structure Dataset (α : Type) where
  size : Nat
  get : Fin size → α

def Dataset.ofArray (xs : Array α) : Dataset α := { size := xs.size, get := fun i => xs[i] }

def Dataset.map (f : α → β) (t : Dataset α) : Dataset β := { size := t.size, get := fun i => f (t.get i) }

def Dataset.toArray (t : Dataset α) : Array α := (Array.finRange t.size).map t.get

private theorem slice_bound {start stop step i : Nat} (hstep : 0 < step)
    (hi : i < (stop - start + step - 1) / step) : start + i * step < stop := by
  have h1 : (i + 1) * step ≤ stop - start + step - 1 := (Nat.le_div_iff_mul_le hstep).mp hi
  rw [Nat.succ_mul] at h1
  omega

/-- The examples at `start, start + step, …` below `stop`. -/
def Dataset.slice (t : Dataset α) (start stop : Nat) (step : PosNat) (h : stop ≤ t.size) : Dataset α :=
  { size := (stop - start + step.val - 1) / step.val
    get := fun i => t.get ⟨start + i.val * step.val, Nat.lt_of_lt_of_le (slice_bound step.property i.isLt) h⟩ }

private def lcgNext (state : UInt64) : UInt64 :=
  state * 6364136223846793005 + 1442695040888963407

/-- Fisher–Yates with a linear congruential generator seeded by `seed`. -/
def shuffle (xs : Array β) (seed : UInt64) : Array β := Id.run do
  let mut result := xs
  let mut state := seed
  for i in [:xs.size - 1] do
    state := lcgNext state
    let j := i + (state % (xs.size - i).toUInt64).toNat
    result := result.swapIfInBounds i j
  return result

/-- The examples in an order drawn by `shuffle` with `seed`. -/
def Dataset.shuffle (t : Dataset α) (seed : UInt64) : Dataset α :=
  let order := TaskClass.shuffle (Array.finRange t.size) seed
  { size := order.size, get := fun i => t.get order[i] }

private abbrev Position (tasks : Array (Dataset α)) := (t : Fin tasks.size) × Fin tasks[t].size

private def positions (tasks : Array (Dataset α)) : Array (Position tasks) :=
  (Array.finRange tasks.size).flatMap fun t => (Array.finRange tasks[t].size).map (Sigma.mk t)

private def Dataset.ofPositions (tasks : Array (Dataset α)) (order : Array (Position tasks)) : Dataset α :=
  { size := order.size, get := fun i => (tasks[order[i].1]).get order[i].2 }

/-- Every example of every task, in an order drawn once by `shuffle` with `seed`. -/
def mixture (tasks : Array (Dataset α)) (seed : UInt64) : Dataset α :=
  Dataset.ofPositions tasks (TaskClass.shuffle (positions tasks) seed)

/-- The examples of each task in turn. -/
def sequence (tasks : Array (Dataset α)) : Dataset α :=
  Dataset.ofPositions tasks (positions tasks)

end Tyr.Data.TaskClass
