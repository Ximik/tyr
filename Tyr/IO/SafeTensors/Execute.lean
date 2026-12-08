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

/-- How a plan's bytes travelled. -/
structure Report where
  items : Nat := 0
  storedBytes : Nat := 0
  viewBytes : Nat := 0
  unalignedBytes : Nat := 0
  movedBytes : Nat := 0
  /-- Wall time of the reads, in nanoseconds. -/
  readNanos : Nat := 0
  /-- Wall time of the items' steps, in nanoseconds. -/
  stepNanos : Nat := 0
  deriving Repr

private def gib (bytes : Nat) : String :=
  let tenths := (bytes * 10 + (1 <<< 29)) / (1 <<< 30)
  s!"{tenths / 10}.{tenths % 10} GiB"

private def seconds (nanos : Nat) : String :=
  let tenths := (nanos + 50000000) / 100000000
  s!"{tenths / 10}.{tenths % 10} s"

/-- One line: bytes stored, how they travelled, and the time of reads and steps. -/
def Report.summary (r : Report) : String :=
  s!"{r.items} items, {gib r.storedBytes} stored ({gib r.viewBytes} viewed, {gib r.unalignedBytes} copied unaligned, {gib r.movedBytes} moved), read {seconds r.readNanos}, steps {seconds r.stepNanos}"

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
    (batchBytes : Nat := 1 <<< 30) (log : Handlers := {}) : IO (α × Report) := do
  let (build, state) := plan.run src
  let errors := state.errors
  unless errors.isEmpty do
    throw <| IO.userError
      s!"{src.path}: the checkpoint does not fit the model:\n  {"\n  ".intercalate (errors.map toString).toList}"
  let mut report : Report := { items := state.items.size }
  let mut values : Array RawTensor := Array.mkEmpty state.items.size
  let groups := batches state.items batchBytes
  for h : g in [:groups.size] do
    let group := groups[g]
    let items := group.filterMap (state.items[·]?)
    let stored := items.foldl (fun acc item => acc ++ item.reads) #[]
    let start ← IO.monoNanosNow
    let loaded ← src.readMany stored device
    let read ← IO.monoNanosNow
    report := { report with
      storedBytes := report.storedBytes + stored.foldl (· + ·.length) 0
      viewBytes := report.viewBytes + loaded.viewBytes
      unalignedBytes := report.unalignedBytes + loaded.unalignedBytes
      movedBytes := report.movedBytes + loaded.movedBytes
      readNanos := report.readNanos + (read - start) }
    let mut offset := 0
    for item in items do
      let inputs := loaded.tensors.extract offset (offset + item.reads.size)
      offset := offset + item.reads.size
      let value ← match item.finish inputs with
        | .ok value => pure value
        | .error err => throw <| IO.userError s!"{src.path}: {item.names}: {err}"
      if value.runtimeShape != item.spec.shape || value.dtype != item.spec.dtype then
        throw <| IO.userError
          s!"{src.path}: {item.names}: the step made shape {value.runtimeShape} and dtype {value.dtype}, the plan says {item.spec.shape} and {item.spec.dtype}"
      values := values.push value
    report := { report with stepNanos := report.stepNanos + ((← IO.monoNanosNow) - read) }
    if groups.size > 1 then
      log.onInfo s!"  loaded {g + 1}/{groups.size} batches"
  match build.run { values } with
  | .ok value => return (value, report)
  | .error err => throw <| IO.userError s!"{src.path}: {err}"

end Tyr.SafeTensors
