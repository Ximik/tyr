import Tyr.IO.SafeTensors.Source
import Tyr.Core.TensorStruct.Indexed

/-! Plans: what a loader needs from a checkpoint, declared against its header
before any tensor data is read.

A loader is a computation in `PlanM device`. It reads the header (`present`,
`stored?`), declares the results it needs, each a `Step` over stored tensors,
and gets back, for each, a `Build`: how to obtain the typed tensor once
everything is loaded. A loader returns the `Build` of its whole record, so its
result is a description, not tensors.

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
  /-- `name` is quantized in blocks of `block` along each axis, and its shape
  is not a whole number of blocks. -/
  | partialBlocks (name : String) (stored : Shape) (block : Nat)
  /-- The plan needs a constant of `dtype`, which the device cannot make. -/
  | constants (dtype : DType) (reason : String)
  deriving Repr, BEq

def LoadError.toString : LoadError → String
  | .missing #[name] => s!"missing '{name}'"
  | .missing names => s!"missing all of {names}"
  | .shape name expected stored => s!"'{name}': expected shape {expected}, stored {stored}"
  | .dtype name expected stored => s!"'{name}': expected dtype {expected}, stored {stored}"
  | .partialBlocks name stored block => s!"'{name}': shape {stored} is not whole blocks of {block}"
  | .constants needed reason => s!"no constants of {needed} on the device: {reason}"

instance : ToString LoadError := ⟨LoadError.toString⟩

/-- An input of a step: a stored tensor of an expected shape and dtype, or a
constant the executor makes: zeros, ones, or the identity matrix of `n` rows. -/
inductive Input where
  | stored (name : String) (spec : TensorSpec)
  | zeros (spec : TensorSpec)
  | ones (spec : TensorSpec)
  | eye (n : Nat) (dtype : DType)

/-- What one result of a plan is made of: its inputs, and the value made of
their tensors once they are on `device`. Steps combine as an applicative, so
a step of several inputs is a function applied to their typed tensors:
`f <$> .stored "w" w <*> .zeros z`. -/
structure Step (device : Device) (α : Type) where
  private mk ::
  inputs : Array Input
  /-- The value, from the tensors of `inputs` in order; `none` if they are
  fewer than `inputs`. -/
  private run : Array RawTensor → Option α

namespace Step

variable {device : Device} {α β : Type}

/-- The stored tensor `name`, required to have shape and dtype `spec`. -/
def stored (name : String) (spec : TensorSpec) : Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.stored name spec], run := fun xs => xs[0]?.map Tensor.ofRaw! }

/-- Zeros of shape and dtype `spec`. -/
def zeros (spec : TensorSpec) : Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.zeros spec], run := fun xs => xs[0]?.map Tensor.ofRaw! }

/-- Ones of shape and dtype `spec`. -/
def ones (spec : TensorSpec) : Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.ones spec], run := fun xs => xs[0]?.map Tensor.ofRaw! }

/-- The identity matrix of `n` rows in `dtype`. -/
def eye (n : Nat) (dtype : DType) : Step device (Tensor ⟨#[n, n], dtype, device⟩) :=
  { inputs := #[.eye n dtype], run := fun xs => xs[0]?.map Tensor.ofRaw! }

instance : Applicative (Step device) where
  pure a := { inputs := #[], run := fun _ => some a }
  seq f x :=
    let x := x ()
    { inputs := f.inputs ++ x.inputs
      run := fun xs => f.run (xs.extract 0 f.inputs.size) <*> x.run (xs.extract f.inputs.size xs.size) }

/-- The values of `steps`, in order. -/
def all : {count : Nat} → Vector (Step device α) count → Step device (Vector α count)
  | 0, _ => pure #v[]
  | _ + 1, steps => (fun init last => init.push last) <$> all steps.pop <*> steps.back

/-- The stored tensors `names`, each of shape `elem` and dtype `dtype`,
stacked along a new first dimension. -/
def stacked {count : Nat} (names : Vector String count) (elem : Shape) (dtype : DType) :
    Step device (Tensor ⟨#[count] ++ elem, dtype, device⟩) :=
  if count = 0 then
    -- The stack of no tensors has no elements.
    zeros ⟨#[count] ++ elem, dtype⟩
  else
    (fun (parts : Vector (Tensor ⟨elem, dtype, device⟩) count) =>
        Tensor.ofRaw! (RawTensor.catMany! (parts.toArray.map (RawTensor.reshape! ·.raw (#[1] ++ elem))) 0))
      <$> all (names.map fun name => stored name ⟨elem, dtype⟩)

/-- `step` with its value erased to the raw tensor. -/
def eval {σ : StaticSpec} (step : Step device (Tensor σ)) (inputs : Array RawTensor) : Option RawTensor :=
  (step.run inputs).map (·.raw)

end Step

/-- An input checked against the header. -/
inductive Resolved where
  | stored (stored : Stored)
  | zeros (spec : TensorSpec)
  | ones (spec : TensorSpec)
  | eye (n : Nat) (dtype : DType)

/-- One result of a plan: its inputs and the step that makes one tensor from
their tensors (`none` if they are too few). `names` are the stored tensors
read. -/
structure Item where
  inputs : Array Resolved
  names : Array String
  finish : Array RawTensor → Option RawTensor

structure PlanState where
  items : Array Item := #[]
  errors : Array LoadError := #[]

/-- How to obtain a value once a plan's items are loaded. Loaders combine
builds as a monad and cannot make one fail: a build has no value only when
its part of the plan recorded an error, and such a plan is not executed. -/
structure Build (α : Type) where
  private mk ::
  /-- The value, from the values of the plan's items in item order. -/
  run : Array RawTensor → Option α

instance : Monad Build where
  pure a := ⟨fun _ => some a⟩
  bind b f := ⟨fun values => (b.run values).bind fun a => (f a).run values⟩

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

/-- The stored shape and dtype of `name`, if the checkpoint has it. -/
def stored? (name : String) : PlanM device (Option TensorSpec) :=
  return (← source).spec? name

/-- The first of `names` the checkpoint has, with its stored shape and dtype. -/
def firstStored? (names : Array String) : PlanM device (Option (String × TensorSpec)) := do
  let src ← source
  return names.findSome? fun name => (src.spec? name).map (name, ·)

/-- The first of `names` the checkpoint has. -/
def firstPresent? (names : Array String) : PlanM device (Option String) :=
  return (← firstStored? names).map (·.1)

/-- Record a problem; planning continues. -/
def fail (error : LoadError) : PlanM device Unit :=
  modify fun s => { s with errors := s.errors.push error }

/-- Record a problem and give this part of the plan a build without a value. -/
def abort (error : LoadError) : PlanM device (Build α) := do
  fail error
  return ⟨fun _ => none⟩

/-- `name` checked against the header. -/
private def check (name : String) (spec : TensorSpec) : PlanM device (Option Stored) := do
  let src ← source
  let some stored := src.tensors[name]? | fail (.missing #[name]); return none
  if stored.shape != spec.shape then fail (.shape name spec.shape stored.shape); return none
  if stored.dtype != spec.dtype then fail (.dtype name spec.dtype stored.dtype); return none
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
    | .zeros spec => resolved := resolved.push (.zeros spec)
    | .ones spec => resolved := resolved.push (.ones spec)
    | .eye n dtype => resolved := resolved.push (.eye n dtype)
    | .stored name spec =>
      names := names.push name
      if let some stored ← check name spec then resolved := resolved.push (.stored stored)
  if resolved.size != step.inputs.size then return ⟨fun _ => none⟩
  let index := (← get).items.size
  modify fun s => { s with
    items := s.items.push { inputs := resolved, names, finish := step.eval } }
  return ⟨fun values => values[index]?.map Tensor.ofRaw!⟩

/-- The stored tensor `name`, required to have shape and dtype `spec`. -/
def tensor (name : String) (spec : TensorSpec) :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  step (.stored name spec)

/-- The first of `names` the checkpoint has, missing if none is. Its stored
dtype must be `spec.dtype`, unless `cast`: then it is converted to
`spec.dtype` from whatever dtype it is stored in. -/
def tensorOf (names : Array String) (spec : TensorSpec) (cast : Bool := false) :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) := do
  let some (name, stored) ← firstStored? names | abort (.missing names)
  if cast then
    step ((·.castDType spec.dtype) <$> Step.stored name ⟨spec.shape, stored.dtype⟩)
  else
    tensor name spec

/-- `tensorOf`, `none` if the checkpoint has none of `names`. -/
def tensorOf? (names : Array String) (spec : TensorSpec) (cast : Bool := false) :
    PlanM device (Option (Build (Tensor ⟨spec.shape, spec.dtype, device⟩))) := do
  if (← firstPresent? names).isNone then return none
  return some (← tensorOf names spec cast)

/-- Zeros of shape and dtype `spec`, read from no stored tensor. -/
def zeros (spec : TensorSpec) : PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  step (.zeros spec)

/-- Ones of shape and dtype `spec`, read from no stored tensor. -/
def ones (spec : TensorSpec) : PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  step (.ones spec)

/-- The identity matrix of `n` rows in `dtype`, read from no stored tensor. -/
def eye (n : Nat) (dtype : DType) : PlanM device (Build (Tensor ⟨#[n, n], dtype, device⟩)) :=
  step (.eye n dtype)

/-- The first of `names` the checkpoint has, with shape `shape` and the dtype
it is stored in. -/
def tensorAnyOf (names : Array String) (shape : Shape) :
    PlanM device (Build (SomeDTypeTensor shape device)) := do
  let some (name, stored) ← firstStored? names | abort (.missing names)
  let t ← tensor name ⟨shape, stored.dtype⟩
  return return ⟨stored.dtype, ← t⟩

/-- `tensorAnyOf`, `none` if the checkpoint has none of `names`. -/
def tensorAnyOf? (names : Array String) (shape : Shape) :
    PlanM device (Option (Build (SomeDTypeTensor shape device))) := do
  if (← firstPresent? names).isNone then return none
  return some (← tensorAnyOf names shape)

/-- The stored tensors `names`, each of shape `elem` and dtype `dtype`,
stacked along a new first dimension. -/
def stack {count : Nat} (names : Vector String count) (elem : Shape) (dtype : DType) :
    PlanM device (Build (Tensor ⟨#[count] ++ elem, dtype, device⟩)) :=
  step (.stacked names elem dtype)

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

end PlanM

end Tyr.SafeTensors
