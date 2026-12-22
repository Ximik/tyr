import Tyr.Lib.Checkpoint.Plan.Step

/-! The plan monad: a loader reads the header, records what it needs and what
does not fit, and gets a `Build` for every result. -/

namespace Tyr.Checkpoint

open Tyr.SafeTensors (Source Stored Read)

/-- What a stored tensor's dtype must be. -/
inductive ExpectedDType where
  | exact (dtype : DType)
  | realFloating
  deriving Repr, BEq

def ExpectedDType.toString : ExpectedDType → String
  | .exact dtype => s!"dtype {dtype}"
  | .realFloating => "a real floating dtype"

instance : ToString ExpectedDType := ⟨ExpectedDType.toString⟩

/-- A reason a plan cannot run, found against the checkpoint's header. -/
inductive LoadError where
  /-- None of `names` is in the checkpoint. -/
  | missing (names : Array String)
  | shape (name : String) (expected stored : Shape)
  | dtype (name : String) (expected : ExpectedDType) (stored : DType)
  /-- `name` is quantized in blocks of `block` along each axis, and its shape
  is not a whole number of blocks. -/
  | partialBlocks (name : String) (stored : Shape) (block : Nat)
  deriving Repr, BEq

def LoadError.toString : LoadError → String
  | .missing #[name] => s!"missing '{name}'"
  | .missing names => s!"missing all of {names}"
  | .shape name expected stored => s!"'{name}': expected shape {expected}, stored {stored}"
  | .dtype name expected stored => s!"'{name}': expected {expected}, stored {stored}"
  | .partialBlocks name stored block => s!"'{name}': shape {stored} is not whole blocks of {block}"

instance : ToString LoadError := ⟨LoadError.toString⟩

/-- An input checked against the header. -/
inductive Resolved where
  | stored (read : Read)
  | zeros (spec : TensorSpec) (numeric : DType.Numeric spec.dtype)
  | ones (spec : TensorSpec) (numeric : DType.Numeric spec.dtype)
  | eye (n : Nat) (dtype : DType) (numeric : DType.Numeric dtype)

/-- One result of a plan: its inputs and the step that makes one tensor from
their tensors (`none` if they are too few). `names` are the stored tensors
read. -/
structure Item where
  inputs : Array Resolved
  names : Array String
  finish : Array (Sigma Tensor) → Option (Sigma Tensor)

structure PlanState where
  items : Array Item := #[]
  errors : Array LoadError := #[]

/-- How to obtain a value once a plan's items are loaded. Loaders combine
builds as a monad. A build has no value only when its part of the plan
recorded an error, and such a plan is not executed. A build fails only where
`PlanM.admitted` rejects the values a stored tensor holds. -/
structure Build (α : Type) where
  private mk ::
  /-- The value, from the values of the plan's items in item order: `none`
  for a part of the plan that recorded an error, an error for stored values
  that were rejected. -/
  run : Array (Sigma Tensor) → Except String (Option α)

instance : Monad Build where
  pure a := ⟨fun _ => .ok (some a)⟩
  bind b f := ⟨fun values => do
    let some a ← b.run values | pure none
    (f a).run values⟩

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

/-- Where and how `name` is stored, if the checkpoint has it. -/
def stored? (name : String) : PlanM device (Option Stored) :=
  return (← source).stored? name

/-- The first of `names` the checkpoint has, with its stored shape and dtype. -/
def firstStored? (names : Array String) : PlanM device (Option (String × Stored)) := do
  let src ← source
  return names.findSome? fun name => (src.stored? name).map (name, ·)

/-- The first of `names` the checkpoint has. -/
def firstPresent? (names : Array String) : PlanM device (Option String) :=
  return (← firstStored? names).map (·.1)

/-- Record a problem; planning continues. -/
def fail (error : LoadError) : PlanM device Unit :=
  modify fun s => { s with errors := s.errors.push error }

/-- Record a problem and give this part of the plan a build without a value. -/
def abort (error : LoadError) : PlanM device (Build α) := do
  fail error
  return ⟨fun _ => .ok none⟩

/-- `name` checked against the header. -/
private def check (name : String) (spec : TensorSpec) (converted : Bool := false) :
    PlanM device (Option Stored) := do
  let src ← source
  let some stored := src.tensors[name]? | fail (.missing #[name]); return none
  if stored.shape != spec.shape then fail (.shape name spec.shape stored.shape); return none
  if !converted && stored.dtype != spec.dtype then fail (.dtype name (.exact spec.dtype) stored.dtype); return none
  return some stored

/-- Check that the checkpoint has `name` with shape and dtype `spec`,
recording a problem if not; nothing is loaded. -/
def expect (name : String) (spec : TensorSpec) : PlanM device Unit :=
  discard <| check (device := device) name spec

/-- One result of the plan, made by `step`. Its stored inputs are checked
against the header. -/
def step {shape : Shape} {dtype : DType} (step : Step device (Tensor ⟨shape, dtype, device⟩)) :
    PlanM device (Build (Tensor ⟨shape, dtype, device⟩)) := do
  let mut resolved := #[]
  let mut names := #[]
  for input in step.inputs do
    match input with
    | .zeros spec h => resolved := resolved.push (.zeros spec h)
    | .ones spec h => resolved := resolved.push (.ones spec h)
    | .eye n dtype h => resolved := resolved.push (.eye n dtype h)
    | .stored name spec =>
      names := names.push name
      if let some stored ← check name spec then resolved := resolved.push (.stored (Read.exact stored))
    | .converted name spec =>
      names := names.push name
      if let some stored ← check name spec (converted := true) then
        resolved := resolved.push (.stored { stored, dtype := spec.dtype })
  if resolved.size != step.inputs.size then return ⟨fun _ => .ok none⟩
  let index := (← get).items.size
  modify fun s => { s with
    items := s.items.push { inputs := resolved, names, finish := step.eval } }
  return ⟨fun values => .ok (values[index]?.bind (Tensor.ofSome? _))⟩

/-- The tensor made by `step`, admitted by `admit` once its values are
loaded: for a type whose values are those tensors that pass a check the
header cannot decide. An error of `admit` fails the load. -/
def admitted {shape : Shape} {dtype : DType} (step : Step device (Tensor ⟨shape, dtype, device⟩))
    (admit : Tensor ⟨shape, dtype, device⟩ → Except String β) : PlanM device (Build β) := do
  let names := step.inputs.filterMap fun
    | .stored name _ | .converted name _ => some name
    | _ => none
  let build ← PlanM.step step
  return ⟨fun values => do
    let some tensor ← build.run values | pure none
    match admit tensor with
    | .ok value => pure (some value)
    | .error reason => throw s!"{", ".intercalate (names.map (s!"'{·}'")).toList}: {reason}"⟩

end PlanM

end Tyr.Checkpoint
