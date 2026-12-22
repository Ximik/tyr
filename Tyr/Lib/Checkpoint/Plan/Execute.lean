import Tyr.Core.FFI.Basic
import Tyr.Lib.Checkpoint.Plan.Tensors

/-! Running a plan: one executor for every loader.

`execute` runs the plan against the header and fails with all its problems if
there are any; tensors of the checkpoint the plan does not use are not read.
A value rejected by `PlanM.admitted` fails the load after the read.
Only then does it read: items in batches of about a gibibyte of stored bytes,
each batch in one native call, each item's step applied as soon as its batch
is in, so a step's inputs are released with their batch. On the CPU a stored
tensor whose bytes start at a 64-byte boundary is a view of the file, not a
copy (`SafeTensors.read`). -/

namespace Tyr.Checkpoint

open Tyr.SafeTensors (Source Stored Read)

private def readsOf (item : Item) : Array Read :=
  item.inputs.filterMap fun | .stored read => some read | _ => none

/-- The stored bytes one native call reads: enough for the reads of a batch to
run back to back, and a bound on what a step's inputs hold at once. -/
private def batchBytes : Nat := 1 <<< 30

private def batches (items : Array Item) : Array (Array Item) := Id.run do
  let mut out : Array (Array Item) := #[]
  let mut current : Array Item := #[]
  let mut bytes := 0
  for item in items do
    let size := (readsOf item).foldl (· + ·.stored.length) 0
    if !current.isEmpty && bytes + size > batchBytes then
      out := out.push current
      current := #[]
      bytes := 0
    current := current.push item
    bytes := bytes + size
  if !current.isEmpty then out := out.push current
  return out

private def zerosOn (spec : TensorSpec) [DType.Numeric spec.dtype] (device : Device) : Sigma Tensor :=
  (Tensor.zerosFor ⟨spec.shape, spec.dtype, device⟩).toSome

private def onesOn (spec : TensorSpec) [DType.Numeric spec.dtype] (device : Device) : Sigma Tensor :=
  (Tensor.onesFor ⟨spec.shape, spec.dtype, device⟩).toSome

private def eyeOn (n : Nat) (dtype : DType) [DType.Numeric dtype] (device : Device) : Sigma Tensor :=
  (Tensor.eyeFor (n := n) dtype device).toSome

/-- Load what `plan` declares from `src` onto `device` and build its value. -/
def execute {α : Type} (src : Source) (device : Device) (plan : PlanM device (Build α)) : IO α := do
  let (build, state) := plan.run src
  let errors := state.errors
  unless errors.isEmpty do
    throw <| IO.userError
      s!"{src.path}: the checkpoint does not fit the model:\n  {"\n  ".intercalate (errors.map toString).toList}"
  let mut values : Array (Sigma Tensor) := Array.mkEmpty state.items.size
  for group in batches state.items do
    let mut loaded := (← SafeTensors.read (group.flatMap readsOf) device).toSubarray
    for item in group do
      let mut inputs := Array.mkEmpty item.inputs.size
      for input in item.inputs do
        match input with
        | .zeros spec _ => inputs := inputs.push (zerosOn spec device)
        | .ones spec _ => inputs := inputs.push (onesOn spec device)
        | .eye n dtype _ => inputs := inputs.push (eyeOn n dtype device)
        | .stored _ =>
          let some tensor := loaded[0]?
            | invariantFailure! s!"{decl_name%}: {src.path}: {item.names}: the native load returned too few tensors"
          inputs := inputs.push tensor
          loaded := loaded.drop 1
      let some value := item.finish inputs
        | invariantFailure! s!"{decl_name%}: {src.path}: {item.names}: the step got too few tensors"
      values := values.push value
  match build.run values with
  | .error reason => throw <| IO.userError s!"{src.path}: the checkpoint holds values the model does not admit:\n  {reason}"
  | .ok none => invariantFailure! s!"{decl_name%}: {src.path}: the plan recorded no error, yet a part of it has no value"
  | .ok (some value) => return value

end Tyr.Checkpoint

namespace Tyr.SafeTensors.Source

open Tyr.Checkpoint

/-- The one tensor `name` of `src` on `device`, in the dtype it is stored in. -/
def load (src : Source) (name : String) (shape : Shape) (device : Device := .CPU) :
    IO (Σ dtype : NumericDType, Tensor ⟨shape, dtype.val, device⟩) :=
  execute src device (PlanM.tensorAnyOf #[name] shape)

/-- The one tensor `name` of `src` on `device`, required to be stored with
shape and dtype `spec`. -/
def loadAs (src : Source) (name : String) (spec : TensorSpec) (device : Device := .CPU) :
    IO (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  execute src device (PlanM.tensor name spec)

end Tyr.SafeTensors.Source
