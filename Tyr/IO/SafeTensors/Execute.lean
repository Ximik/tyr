import Tyr.IO.Log
import Tyr.IO.SafeTensors.Plan

/-! Running a plan: one executor for every loader.

`execute` runs the plan against the header and fails with all its problems if
there are any; tensors of the checkpoint the plan does not use are not read.
Only then does it read: items in batches of
about `batchBytes` stored bytes, each batch in one native call, each item's
step applied as soon as its batch is in, so a step's inputs are released with
their batch. On the CPU a stored tensor whose bytes start at a multiple of its
element width is a view of the file, not a copy (`RawTensor.safeTensorsLoad`). -/

namespace Tyr.SafeTensors

open Tyr.Log

private def batches (items : Array Item) (batchBytes : Nat) : Array (Array Nat) := Id.run do
  let mut out : Array (Array Nat) := #[]
  let mut current : Array Nat := #[]
  let mut bytes := 0
  for h : i in [:items.size] do
    let size := items[i].reads.foldl (· + ·.length) 0
    if !current.isEmpty && bytes + size > batchBytes then
      out := out.push current
      current := #[]
      bytes := 0
    current := current.push i
    bytes := bytes + size
  if !current.isEmpty then out := out.push current
  return out

/-- Load what `plan` declares from `src` onto `device` and build its value. -/
def execute {α : Type} (src : Source) (device : Device) (plan : PlanM device (Build α))
    (batchBytes : Nat := 1 <<< 30) (log : Handlers := {}) : IO α := do
  let (build, state) := plan.run src
  let errors := state.errors
  unless errors.isEmpty do
    throw <| IO.userError
      s!"{src.path}: the checkpoint does not fit the model:\n  {"\n  ".intercalate (errors.map toString).toList}"
  let mut values : Array RawTensor := Array.mkEmpty state.items.size
  let groups := batches state.items batchBytes
  for h : g in [:groups.size] do
    let group := groups[g]
    let items := group.filterMap (state.items[·]?)
    let stored := items.foldl (fun acc item => acc ++ item.reads) #[]
    let loaded ← src.readMany stored device
    let mut offset := 0
    for item in items do
      let inputs := loaded.extract offset (offset + item.reads.size)
      offset := offset + item.reads.size
      let value ← match item.finish inputs with
        | .ok value => pure value
        | .error err => throw <| IO.userError s!"{src.path}: {item.names}: {err}"
      if value.runtimeShape != item.spec.shape || value.dtype != item.spec.dtype then
        throw <| IO.userError
          s!"{src.path}: {item.names}: the step made shape {value.runtimeShape} and dtype {value.dtype}, the plan says {item.spec.shape} and {item.spec.dtype}"
      values := values.push value
    if groups.size > 1 then
      log.onInfo s!"  loaded {g + 1}/{groups.size} batches"
  match build.run { values } with
  | .ok value => return value
  | .error err => throw <| IO.userError s!"{src.path}: {err}"

end Tyr.SafeTensors
