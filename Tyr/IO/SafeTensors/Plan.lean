import Tyr.IO.SafeTensors.Source
import Tyr.Core.TensorStruct.Indexed

/-! Plans: what a loader needs from a checkpoint, declared against its header
before any tensor data is read.

A loader is a computation in `PlanM device`. It reads the header (`present`,
`stored?`), declares the tensors it needs and gets back, for each, a `Build`:
how to obtain the typed tensor once everything is loaded. A loader returns the
`Build` of its whole record, so its result is a description, not tensors.

Planning does not stop at the first problem. Every missing name, wrong shape
and wrong dtype is recorded, and `execute` (in `Tyr.IO.SafeTensors.Execute`)
reports them together before it reads a byte of tensor data. -/

namespace Tyr.SafeTensors

/-- A reason a plan cannot run, found against the checkpoint's header. -/
inductive LoadError where
  /-- None of `names` is in the checkpoint. -/
  | missing (names : Array String)
  | shape (name : String) (expected stored : Shape)
  | dtype (name : String) (expected stored : DType)
  /-- Two parts of the plan claim the same tensor. -/
  | claimedTwice (name : String)
  /-- `name` is quantized in blocks of `block` along each axis, and its shape
  is not a whole number of blocks. -/
  | partialBlocks (name : String) (stored : Shape) (block : Nat)
  deriving Repr, BEq

def LoadError.toString : LoadError → String
  | .missing #[name] => s!"missing '{name}'"
  | .missing names => s!"missing all of {names}"
  | .shape name expected stored => s!"'{name}': expected shape {expected}, stored {stored}"
  | .dtype name expected stored => s!"'{name}': expected dtype {expected}, stored {stored}"
  | .claimedTwice name => s!"'{name}' is claimed twice"
  | .partialBlocks name stored block => s!"'{name}': shape {stored} is not whole blocks of {block}"

instance : ToString LoadError := ⟨LoadError.toString⟩

/-- One read of a stored tensor: its name, the shape the plan expects, and the
dtype it requires, if it requires one. -/
structure Read where
  name : String
  shape : Shape
  dtype? : Option DType

/-- One result of a plan: the stored tensors it reads and the step that makes
one tensor of them. `finish` gets the stored tensors in order, on the plan's
device; its result must have shape and dtype `spec`. -/
structure Item where
  reads : Array Stored
  names : Array String
  spec : TensorSpec
  finish : Array RawTensor → Except String RawTensor

structure PlanState where
  items : Array Item := #[]
  claimed : Std.HashSet String := {}
  errors : Array LoadError := #[]

/-- The values of a plan's items, in item order, on the plan's device. -/
structure Results where
  values : Array RawTensor

/-- How to obtain a value once a plan's items are loaded. -/
abbrev Build := ReaderT Results (Except String)

/-- A loader for a checkpoint, producing tensors on `device`. -/
def PlanM (_device : Device) (α : Type) : Type := StateT PlanState (ReaderT Source Id) α

instance {device : Device} : Monad (PlanM device) :=
  inferInstanceAs (Monad (StateT PlanState (ReaderT Source Id)))

instance {device : Device} : MonadStateOf PlanState (PlanM device) :=
  inferInstanceAs (MonadStateOf PlanState (StateT PlanState (ReaderT Source Id)))

instance {device : Device} : MonadReaderOf Source (PlanM device) :=
  inferInstanceAs (MonadReaderOf Source (StateT PlanState (ReaderT Source Id)))

namespace PlanM

variable {device : Device} {α β : Type}

/-- Run `plan` against `src`: its `Build` and what it recorded. -/
def run (plan : PlanM device α) (src : Source) : α × PlanState :=
  (StateT.run plan {}).run src

/-- The checkpoint being planned against. -/
def source : PlanM device Source := read

/-- Whether the checkpoint has a tensor `name`. -/
def present (name : String) : PlanM device Bool :=
  return (← source).contains name

/-- The first of `names` the checkpoint has. -/
def firstPresent? (names : Array String) : PlanM device (Option String) :=
  return (← source).find? names

/-- The stored shape and dtype of `name`, if the checkpoint has it. -/
def stored? (name : String) : PlanM device (Option TensorSpec) :=
  return (← source).spec? name

/-- Record a problem; planning continues. -/
def fail (error : LoadError) : PlanM device Unit :=
  modify fun s => { s with errors := s.errors.push error }

/-- A `Build` for a part of the plan that failed: `execute` never runs it,
because a failed plan is not executed. -/
def failed (what : String) : Build α :=
  throw s!"{what} was not planned"

/-- The value of item `index`. -/
private def itemValue (index : Nat) (spec : TensorSpec) : Build (Tensor ⟨spec.shape, spec.dtype, device⟩) := do
  let some raw := (← read).values[index]? | throw s!"item {index} has no value"
  return Tensor.ofRaw! raw

/-- Claim `read` and check it against the header. -/
private def claim (read : Read) : PlanM device (Option Stored) := do
  let src ← source
  let some stored := src.tensors[read.name]? | fail (.missing #[read.name]); return none
  if (← get).claimed.contains read.name then fail (.claimedTwice read.name); return none
  modify fun s => { s with claimed := s.claimed.insert read.name }
  if stored.shape != read.shape then fail (.shape read.name read.shape stored.shape); return none
  if let some dtype := read.dtype? then
    if stored.dtype != dtype then fail (.dtype read.name dtype stored.dtype); return none
  return some stored

/-- One result of shape and dtype `spec`, made by `finish` from the stored
tensors `reads`. -/
def custom (reads : Array Read) (spec : TensorSpec)
    (finish : Array RawTensor → Except String RawTensor) :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) := do
  let mut stored := #[]
  for r in reads do
    if let some s ← claim r then stored := stored.push s
  if stored.size != reads.size then return failed s!"'{(reads.map (·.name))}'"
  let index := (← get).items.size
  modify fun s => { s with items := s.items.push { reads := stored, names := reads.map (·.name), spec, finish } }
  return itemValue index spec

private def only (xs : Array RawTensor) : Except String RawTensor :=
  match xs[0]? with
  | some x => .ok x
  | none => .error "no stored tensor"

/-- The stored tensor `name`, required to have shape and dtype `spec`. -/
def tensor (name : String) (spec : TensorSpec) :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  custom #[{ name, shape := spec.shape, dtype? := some spec.dtype }] spec only

/-- The first of `names` the checkpoint has, as `tensor`; missing if none is. -/
def tensorOf (names : Array String) (spec : TensorSpec) :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) := do
  match ← firstPresent? names with
  | some name => tensor name spec
  | none => fail (.missing names); return failed s!"{names}"

/-- The first of `names` the checkpoint has, as `tensor`; `none` if none is. -/
def tensorOf? (names : Array String) (spec : TensorSpec) :
    PlanM device (Option (Build (Tensor ⟨spec.shape, spec.dtype, device⟩))) := do
  match ← firstPresent? names with
  | some name => return some (← tensor name spec)
  | none => return none

/-- The first of `names` the checkpoint has, in whatever dtype it is stored,
converted to `spec.dtype`. -/
def tensorCastOf (names : Array String) (spec : TensorSpec) :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) := do
  let some name ← firstPresent? names | fail (.missing names); return failed s!"{names}"
  custom #[{ name, shape := spec.shape, dtype? := none }] spec
    fun xs => return RawTensor.castDType (← only xs) spec.dtype

/-- A result read from no stored tensor: `make` alone produces it. -/
def made (spec : TensorSpec) (make : Unit → Except String RawTensor) :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  custom #[] spec fun _ => make ()

/-- The first of `names` the checkpoint has, with shape `shape` and the dtype
it is stored in. -/
def tensorAnyOf (names : Array String) (shape : Shape) :
    PlanM device (Build (SomeDTypeTensor shape device)) := do
  let some name ← firstPresent? names | fail (.missing names); return failed s!"{names}"
  let some spec ← stored? name | fail (.missing #[name]); return failed name
  let t ← tensor name ⟨shape, spec.dtype⟩
  return return ⟨spec.dtype, ← t⟩

/-- `tensorAnyOf`, `none` if the checkpoint has none of `names`. -/
def tensorAnyOf? (names : Array String) (shape : Shape) :
    PlanM device (Option (Build (SomeDTypeTensor shape device))) := do
  if (← firstPresent? names).isNone then return none
  return some (← tensorAnyOf names shape)

/-- The stored tensors `names`, each of shape `elem` and dtype `dtype`,
stacked along a new first dimension. -/
def stack {count : Nat} (names : Vector String count) (elem : Shape) (dtype : DType) :
    PlanM device (Build (Tensor ⟨#[count] ++ elem, dtype, device⟩)) :=
  custom (names.toArray.map fun name => { name, shape := elem, dtype? := some dtype })
    ⟨#[count] ++ elem, dtype⟩
    fun xs => RawTensor.catMany? (xs.map (RawTensor.reshape! · (#[1] ++ elem))) 0

/-- Plan a `Select`: the branch `b` chooses. -/
def select {α β : Type} (b : Bool) (onFalse : PlanM device (Build α)) (onTrue : PlanM device (Build β)) :
    PlanM device (Build (Select α β b)) :=
  match b with
  | false => return Select.ofFalse <$> (← onFalse)
  | true => return Select.ofTrue <$> (← onTrue)

/-- Plan a `DVector`, position by position. -/
def dvector {n : Nat} {α : Fin n → Type} (f : (i : Fin n) → PlanM device (Build (α i))) :
    PlanM device (Build (DVector α)) := do
  let builds ← DVector.ofFnM (α := fun i => Build (α i)) f
  return DVector.From.mapM (fun _ b => b) builds

end PlanM

end Tyr.SafeTensors
