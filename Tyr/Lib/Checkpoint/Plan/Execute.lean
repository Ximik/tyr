import Tyr.Core.FFI.Basic
import Tyr.Core.FFI.ConstantSupport
import Tyr.Core.FFI.Runtime
import Tyr.Lib.Checkpoint.Plan.Tensors

/-! Running a plan: one executor for every loader.

`execute` runs the plan against the header and fails with all its problems if
there are any, among them a dtype the plan needs a constant of and the device
cannot make; tensors of the checkpoint the plan does not use are not read.
Only then does it read: items in batches of about a gibibyte of stored bytes,
each batch in one native call, each item's step applied as soon as its batch
is in, so a step's inputs are released with their batch. On the CPU a stored
tensor whose bytes start at a 64-byte boundary is a view of the file, not a
copy (`RawTensor.safeTensorsLoad`). -/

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

/-- The dtypes `items` need constants of that `device` cannot make. -/
private def missingConstants (items : Array Item) (device : Device) : IO (Array LoadError) := do
  let mut seen : Array DType := #[]
  let mut errors := #[]
  for item in items do
    for input in item.inputs do
      let dtype ← match input with
        | .zeros spec | .ones spec => pure spec.dtype
        | .eye _ dtype => pure dtype
        | .stored _ => continue
      if seen.contains dtype then continue
      seen := seen.push dtype
      try discard <| dtype.acquireConstantSupport device
      catch err => errors := errors.push (.constants dtype (toString err))
  return errors

private def zerosOn (spec : TensorSpec) (device : Device) : IO RawTensor := do
  let support ← spec.dtype.acquireConstantSupport device
  let _ := support.down
  return (Tensor.zerosFor ⟨spec.shape, spec.dtype, device⟩).raw

private def onesOn (spec : TensorSpec) (device : Device) : IO RawTensor := do
  let support ← spec.dtype.acquireConstantSupport device
  let _ := support.down
  return (Tensor.onesFor ⟨spec.shape, spec.dtype, device⟩).raw

private def eyeOn (n : Nat) (dtype : DType) (device : Device) : IO RawTensor := do
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  return (Tensor.eyeFor (n := n) dtype device).raw

/-- Load what `plan` declares from `src` onto `device` and build its value. -/
def execute {α : Type} (src : Source) (device : Device) (plan : PlanM device (Build α)) : IO α := do
  let (build, state) := plan.run src
  let errors := state.errors ++ (← missingConstants state.items device)
  unless errors.isEmpty do
    throw <| IO.userError
      s!"{src.path}: the checkpoint does not fit the model:\n  {"\n  ".intercalate (errors.map toString).toList}"
  let profile := (← IO.getEnv "TYR_LOAD_PROFILE").isSome
  let sync : IO Unit := if profile then (match device.val with | .CUDA _ => cuda_synchronize | _ => pure ()) else pure ()
  let now : IO Nat := do sync; IO.monoNanosNow
  let mut readNs := 0
  let mut stepNs := 0
  let mut readBytes := 0
  let mut readCount := 0
  let mut slow : Array (Nat × String × Nat) := #[]
  let mut values : Array RawTensor := Array.mkEmpty state.items.size
  for group in batches state.items do
    let reads := group.flatMap readsOf
    let t0 ← now
    let mut loaded := (← RawTensor.safeTensorsLoad reads device).toSubarray
    let t1 ← now
    readNs := readNs + (t1 - t0)
    readBytes := readBytes + reads.foldl (· + ·.stored.length) 0
    readCount := readCount + reads.size
    for item in group do
      let s0 ← now
      let mut inputs := Array.mkEmpty item.inputs.size
      for input in item.inputs do
        match input with
        | .zeros spec => inputs := inputs.push (← zerosOn spec device)
        | .ones spec => inputs := inputs.push (← onesOn spec device)
        | .eye n dtype => inputs := inputs.push (← eyeOn n dtype device)
        | .stored _ =>
          let some raw := loaded[0]?
            | throw <| IO.userError s!"{src.path}: {item.names}: the native load returned too few tensors"
          inputs := inputs.push raw
          loaded := loaded.drop 1
      let some value := item.finish inputs
        | throw <| IO.userError s!"{src.path}: {item.names}: the step got too few tensors"
      values := values.push value
      if profile then
        let s1 ← now
        stepNs := stepNs + (s1 - s0)
        slow := slow.push (s1 - s0, toString item.names, item.inputs.size)
  if profile then
    let gb := readBytes.toFloat / 1e9
    IO.eprintln s!"[load-profile] items {state.items.size} reads {readCount} bytes {gb} GB read {readNs.toFloat / 1e9} s ({gb / (readNs.toFloat / 1e9)} GB/s) steps {stepNs.toFloat / 1e9} s"
    for (ns, names, inputs) in (slow.qsort (·.1 > ·.1)).extract 0 8 do
      IO.eprintln s!"[load-profile] step {ns.toFloat / 1e6} ms inputs {inputs} {names}"
  let some value := build.run values
    | throw <| IO.userError s!"{src.path}: the plan recorded no error, yet a part of it has no value"
  return value

end Tyr.Checkpoint

namespace Tyr.SafeTensors.Source

open Tyr.Checkpoint

/-- The one tensor `name` of `src` on `device`, in the dtype it is stored in. -/
def load (src : Source) (name : String) (shape : Shape) (device : Device := .CPU) :
    IO (SomeDTypeTensor shape device) :=
  execute src device (PlanM.tensorAnyOf #[name] shape)

/-- The one tensor `name` of `src` on `device`, required to be stored with
shape and dtype `spec`. -/
def loadAs (src : Source) (name : String) (spec : TensorSpec) (device : Device := .CPU) :
    IO (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  execute src device (PlanM.tensor name spec)

end Tyr.SafeTensors.Source
