import Tyr.Core.FFI.Basic
import Tyr.Core.FFI.ConstantSupport
import Tyr.IO.SafeTensors.Plan

/-! Running a plan: one executor for every loader.

`execute` runs the plan against the header and fails with all its problems if
there are any, among them a dtype the plan needs zeros of and the device
cannot make; tensors of the checkpoint the plan does not use are not read.
Only then does it read: items in batches of about `batchBytes` stored bytes,
each batch in one native call, each item's step applied as soon as its batch
is in, so a step's inputs are released with their batch. On the CPU a stored
tensor whose bytes start at a 64-byte boundary is a view of the file, not a
copy (`RawTensor.safeTensorsLoad`). -/

namespace Tyr.SafeTensors

private def storedOf (item : Item) : Array Stored :=
  item.inputs.filterMap fun | .stored stored => some stored | .zeros _ => none

private def batches (items : Array Item) (batchBytes : Nat) : Array (Array Item) := Id.run do
  let mut out : Array (Array Item) := #[]
  let mut current : Array Item := #[]
  let mut bytes := 0
  for item in items do
    let size := (storedOf item).foldl (· + ·.length) 0
    if !current.isEmpty && bytes + size > batchBytes then
      out := out.push current
      current := #[]
      bytes := 0
    current := current.push item
    bytes := bytes + size
  if !current.isEmpty then out := out.push current
  return out

/-- The dtypes `items` need zeros of that `device` cannot make. -/
private def missingConstants (items : Array Item) (device : Device) : IO (Array LoadError) := do
  let mut seen : Array DType := #[]
  let mut errors := #[]
  for item in items do
    for input in item.inputs do
      let .zeros spec := input | continue
      if seen.contains spec.dtype then continue
      seen := seen.push spec.dtype
      try discard <| spec.dtype.acquireConstantSupport device
      catch err => errors := errors.push (.constants spec.dtype (toString err))
  return errors

private def zerosOn (spec : TensorSpec) (device : Device) : IO RawTensor := do
  let support ← spec.dtype.acquireConstantSupport device
  let _ := support.down
  return (Tensor.zerosFor ⟨spec.shape, spec.dtype, device⟩).raw

/-- Load what `plan` declares from `src` onto `device` and build its value. -/
def execute {α : Type} (src : Source) (device : Device) (plan : PlanM device (Build α))
    (batchBytes : Nat := 1 <<< 30) : IO α := do
  let (build, state) := plan.run src
  let errors := state.errors ++ (← missingConstants state.items device)
  unless errors.isEmpty do
    throw <| IO.userError
      s!"{src.path}: the checkpoint does not fit the model:\n  {"\n  ".intercalate (errors.map toString).toList}"
  let mut values : Array RawTensor := Array.mkEmpty state.items.size
  for group in batches state.items batchBytes do
    let mut loaded := (← src.readMany (group.flatMap storedOf) device).toSubarray
    for item in group do
      let mut inputs := Array.mkEmpty item.inputs.size
      for input in item.inputs do
        match input with
        | .zeros spec => inputs := inputs.push (← zerosOn spec device)
        | .stored _ =>
          let some raw := loaded[0]?
            | throw <| IO.userError s!"{src.path}: {item.names}: the native load returned too few tensors"
          inputs := inputs.push raw
          loaded := loaded.drop 1
      let value ← match item.finish inputs with
        | .ok value => pure value
        | .error err => throw <| IO.userError s!"{src.path}: {item.names}: {err}"
      if value.runtimeShape != item.spec.shape || value.dtype != item.spec.dtype then
        throw <| IO.userError
          s!"{src.path}: {item.names}: the step made shape {value.runtimeShape} and dtype {value.dtype}, the plan says {item.spec.shape} and {item.spec.dtype}"
      values := values.push value
  match build.run { values } with
  | .ok value => return value
  | .error err => throw <| IO.userError s!"{src.path}: {err}"

end Tyr.SafeTensors
