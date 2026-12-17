import Tyr.Core.TensorStruct
import Tyr.Core.Torch
import Tyr.Core.Typed.Neural
import Tyr.IO.SafeTensors.Source
import Lean.Data.Json
import Lean.Data.Json.FromToJson

/-!
# Tyr.Lib.Checkpoint.Snapshot

`Tyr.Lib.Checkpoint.Snapshot` provides model-agnostic checkpoint persistence based on `TensorStruct`.
It enables saving and restoring parameter trees (and mirrored optimizer trees) without
model-specific serialization code.

## Major Components

- `CheckpointMeta`: iteration/loss metadata persisted with checkpoints.
- Generic tensor-tree save/load via `saveParams` and `loadParams`.
- Full checkpoint helpers (`saveCheckpoint`, `loadCheckpoint`).
- Optimizer-state variants that reuse the same TensorStruct traversal patterns.

## Scope

This module targets straightforward local checkpoint persistence for training workflows.
It prioritizes generic structure traversal and reproducible load/save behavior over
custom binary formats or distributed snapshot orchestration.
-/

namespace Tyr.Checkpoint

open Tyr

/-- Checkpoint metadata. Version 2 persists the exact IEEE-754 loss bits. -/
structure CheckpointMeta where
  iteration : Nat
  bestValLoss : Float
  trainLoss : Float
  optimCount : Nat := 0
  deriving Repr

private structure MetadataV2 where
  version : Nat
  iteration : Nat
  bestValLossBits : UInt64
  trainLossBits : UInt64
  optimCount : Nat
  deriving Lean.ToJson, Lean.FromJson

/-- A fresh directory under `parent`, as its name and its path. -/
private def newPrivateDir (parent : System.FilePath) : IO (String × System.FilePath) := do
  IO.FS.createDirAll parent
  let nonce ← IO.rand 0 18446744073709551615
  let name := s!"snapshot-{← IO.monoMsNow}-{nonce}"
  -- mkdir is exclusive: a collision fails without touching existing data.
  IO.FS.createDir (parent / name)
  pure (name, parent / name)

private def writeFileAtomic (path : System.FilePath) (content : String) : IO Unit := do
  let (_, scratch) ← newPrivateDir (path.parent.getD ".")
  try
    let temporary := scratch / "pending"
    IO.FS.writeFile temporary content
    IO.FS.rename temporary path
  finally
    -- Once rename succeeds, cleanup must not report a failed publication:
    -- callers could otherwise remove the snapshot now named by CURRENT.
    try IO.FS.removeDirAll scratch catch _ => pure ()

/-- Write versioned, lossless metadata by atomically replacing the file. -/
def saveCheckpointMeta (m : CheckpointMeta) (path : System.FilePath) : IO Unit := do
  let encoded : MetadataV2 := {
    version := 2, iteration := m.iteration, optimCount := m.optimCount
    bestValLossBits := m.bestValLoss.toBits, trainLossBits := m.trainLoss.toBits
  }
  writeFileAtomic path (Lean.toJson encoded).pretty

private def parseLegacyMeta (content : String) : Except String CheckpointMeta := do
  let mut fields : List (String × String) := []
  for raw in content.splitOn "\n" do
    let line := raw.trimAscii.toString
    if line.isEmpty then continue
    let [key, value] := line.splitOn "="
      | throw s!"Malformed checkpoint metadata line: {line}"
    if fields.any (fun entry => entry.1 == key) then
      throw s!"Duplicate checkpoint metadata field: {key}"
    fields := (key, value.trimAscii.toString) :: fields
  let required := fun key => match fields.lookup key with
    | some value => Except.ok value
    | none => Except.error s!"Missing checkpoint metadata field: {key}"
  let parseNat := fun key (value : String) => match value.toNat? with
    | some value => Except.ok value
    | none => Except.error s!"Invalid Nat value for {key}: {value}"
  let parseFloat := fun key value => do
    let json ← Lean.Json.parse value
    (Lean.fromJson? json : Except String Float).mapError
      (fun err => s!"Invalid Float value for {key}: {err}")
  let iteration ← parseNat "iteration" (← required "iteration")
  let bestValLoss ← parseFloat "bestValLoss" (← required "bestValLoss")
  let trainLoss ← parseFloat "trainLoss" (← required "trainLoss")
  let optimCount ← parseNat "optimCount" ((fields.lookup "optimCount").getD "0")
  pure { iteration, bestValLoss, trainLoss, optimCount }

/-- Read version 2 metadata or validated legacy key=value metadata. -/
def loadCheckpointMeta (path : System.FilePath) : IO CheckpointMeta := do
  let content ← IO.FS.readFile path
  let parsed : Except String CheckpointMeta := do
    if content.trimAscii.toString.startsWith "{" then
      let json ← Lean.Json.parse content
      let m ← (Lean.fromJson? json : Except String MetadataV2)
      if m.version != 2 then throw s!"Unsupported checkpoint metadata version: {m.version}"
      pure {
        iteration := m.iteration
        optimCount := m.optimCount
        bestValLoss := Float.ofBits m.bestValLossBits
        trainLoss := Float.ofBits m.trainLossBits
      }
    else
      parseLegacyMeta content
  IO.ofExcept parsed

/-- Pin one committed snapshot directory for a multi-file read. Flat legacy
directories are returned unchanged. Use the returned directory for every file
in the read rather than resolving the pointer again between files. -/
def resolveSnapshot (dir : System.FilePath) (pointer : String := "CURRENT") : IO System.FilePath := do
  let manifest : System.FilePath := dir / pointer
  if !(← manifest.pathExists) then return dir
  let name := (← IO.FS.readFile manifest).trimAscii.toString
  if !name.startsWith "snapshot-" || name.contains '/' || name.contains '\\' || name.contains '.' then
    throw <| IO.userError s!"Invalid checkpoint snapshot pointer: {manifest}"
  let snapshot := dir / ".snapshots" / name
  if !(← snapshot.isDir) then
    throw <| IO.userError s!"Missing checkpoint snapshot: {snapshot}"
  pure snapshot

/-- Publish an immutable snapshot only after its writer completes. Previous
snapshots remain readable by concurrent loaders. This gives atomic visibility,
not a power-loss durability guarantee; old snapshots can be pruned offline. -/
def publishSnapshot (dir : System.FilePath) (pointer : String)
    (write : System.FilePath → IO Unit) : IO Unit := do
  let (name, snapshot) ← newPrivateDir (dir / ".snapshots")
  try
    write snapshot
    writeFileAtomic (dir / pointer) name
  catch e =>
    IO.FS.removeDirAll snapshot
    throw e

/-- Check whether a committed checkpoint has metadata. -/
def checkpointExists (dir : System.FilePath) : IO Bool := do
  let snapshot ← resolveSnapshot dir
  (snapshot / "meta.txt").pathExists

/-! ## TensorStruct-based Save/Load

A tree of tensors is stored in a SafeTensors file under a root name: every
leaf is the tensor `<root>.<path>`, its path written with dots, fields by name
and container positions by number. One file can hold several trees under
different roots. Loading checks the file against a template leaf by leaf, by
name, so a field that was renamed, added or removed is an error, not a tensor
read into another field.
-/

private def leafName (root : String) (path : TensorLeafPath) : String :=
  path.segments.foldl (init := root) fun name segment =>
    match segment with
    | .field field => s!"{name}.{field}"
    | .index index => s!"{name}.{index}"

/-- The leaves of `x` with their names under `root`. -/
private def namedLeaves [TensorStruct α] (x : α) (root : String) : Array (String × RawTensor) :=
  TensorStruct.foldAt (fun _ path tensor leaves => leaves.push (leafName root path, tensor.raw)) .diff {} #[] x

private structure Wanted where
  name : String
  shape : Shape
  dtype : DType
  device : Device

/-- The tree under `root` in `src`, with the shapes, dtypes and devices of
`template`. Fails, naming every problem, unless the tensors under `root` are
exactly the leaves of `template` with their shapes and dtypes. -/
private def loadTree [TensorStruct α] (src : SafeTensors.Source) (root : String) (template : α) : IO α := do
  let wanted : Array Wanted := TensorStruct.foldAt (fun {σ} _ path _ acc =>
    acc.push { name := leafName root path, shape := σ.shape, dtype := σ.dtype, device := σ.device }) .diff {} #[] template
  let mut problems : Array String := #[]
  let mut reads : Array (Wanted × SafeTensors.Stored) := #[]
  for leaf in wanted do
    match src.tensors[leaf.name]? with
    | none => problems := problems.push s!"missing '{leaf.name}'"
    | some stored =>
      if stored.shape != leaf.shape then
        problems := problems.push s!"'{leaf.name}': shape mismatch: expected {leaf.shape}, stored {stored.shape}"
      else if stored.dtype != leaf.dtype then
        problems := problems.push s!"'{leaf.name}': dtype mismatch: expected {leaf.dtype}, stored {stored.dtype}"
      else
        reads := reads.push (leaf, stored)
  let names : Std.HashSet String := wanted.foldl (fun names leaf => names.insert leaf.name) {}
  for (name, _) in src.tensors do
    if (name == root || name.startsWith s!"{root}.") && !names.contains name then
      problems := problems.push s!"'{name}' is not in the model"
  unless problems.isEmpty do
    let shown := problems.qsort (· < ·) |>.extract 0 20
    let more := if problems.size > 20 then s!"\n  … {problems.size - 20} more" else ""
    throw <| IO.userError
      s!"{src.path}: the checkpoint does not fit the model:\n  {"\n  ".intercalate shown.toList}{more}"
  let mut loaded : Std.HashMap String (Sigma Tensor) := {}
  let devices : Array Device := reads.foldl (fun devices (leaf, _) =>
    if devices.contains leaf.device then devices else devices.push leaf.device) #[]
  for device in devices do
    let group := reads.filter (·.1.device == device)
    let tensors ← SafeTensors.read (group.map (SafeTensors.Read.exact ·.2)) device
    for ((leaf, _), tensor) in group.zip tensors do
      loaded := loaded.insert leaf.name tensor
  TensorStruct.mapAtM (m := IO) (fun _ path _ => do
    let name := leafName root path
    let some tensor := loaded[name]? | invariantFailure! s!"{decl_name%}: {src.path}: '{name}' was not read"
    let some tensor := Tensor.ofSome? _ tensor
      | invariantFailure! s!"{decl_name%}: {src.path}: '{name}' was read with another specification"
    pure tensor) .diff {} template

/-- The tree stored under `root` in the SafeTensors file `file`. The template
fixes every shape and dtype and selects the destination devices. -/
def loadParamsIn [TensorStruct α] (file : System.FilePath) (root : String) (template : α)
    (asParameters : Bool := true) : IO α := do
  let result ← loadTree (← SafeTensors.Source.open file) root template
  if asParameters then TensorStruct.makeLeafParams result else pure (TensorStruct.detach result)

/-- Save every tensor of `params` to `<dir>/<namePrefix>.safetensors` under
the root `namePrefix`. -/
def saveParams [TensorStruct α]
    (params : α)
    (dir : System.FilePath)
    (namePrefix : String := "param")
    : IO Unit := do
  IO.FS.createDirAll dir
  RawTensor.saveSafeTensors (dir / s!"{namePrefix}.safetensors") (namedLeaves params namePrefix)

/-- Load what `saveParams` saved in `dir` under `namePrefix`.
    The template fixes every shape and dtype and selects the destination devices. -/
def loadParams [TensorStruct α]
    (template : α)
    (dir : System.FilePath)
    (namePrefix : String := "param")
    (asParameters : Bool := true)
    : IO α :=
  loadParamsIn (dir / s!"{namePrefix}.safetensors") namePrefix template asParameters

/-- The file of a snapshot that holds its tensors. -/
def stateFile (snapshot : System.FilePath) : System.FilePath := snapshot / "state.safetensors"

/-- Save full checkpoint (params + metadata) -/
def saveCheckpoint [TensorStruct α]
    (params : α)
    (iteration : Nat)
    (bestValLoss : Float)
    (trainLoss : Float)
    (dir : System.FilePath)
    (namePrefix : String := "param")
    : IO Unit := do
  publishSnapshot dir "CURRENT" fun snapshot => do
    RawTensor.saveSafeTensors (stateFile snapshot) (namedLeaves params namePrefix)
    saveCheckpointMeta { iteration, bestValLoss, trainLoss } (snapshot / "meta.txt")

/-- Load checkpoint (params + metadata) -/
def loadCheckpoint [TensorStruct α]
    (template : α)
    (dir : System.FilePath)
    (namePrefix : String := "param")
    : IO (α × CheckpointMeta) := do
  let snapshot ← resolveSnapshot dir
  let m ← loadCheckpointMeta (snapshot / "meta.txt")
  let params ← loadParamsIn (stateFile snapshot) namePrefix template
  return (params, m)

/-! ## Optimizer State Checkpointing

Optimizer states that mirror the model structure (like Adam's mu/nu) are
trees under their own roots, `optim_mu` and `optim_nu`.
-/

/-- Save optimizer state (for optimizers with matching structure like Adam) -/
def saveOptimizerState [TensorStruct α]
    (mu nu : α)
    (count : Nat)
    (dir : System.FilePath)
    : IO Unit := do
  publishSnapshot dir "OPTIMIZER_CURRENT" fun snapshot => do
    RawTensor.saveSafeTensors (stateFile snapshot) (namedLeaves mu "optim_mu" ++ namedLeaves nu "optim_nu")
    IO.FS.writeFile (snapshot / "optim_count.txt") (toString count)

/-- Load optimizer state -/
def loadOptimizerState [TensorStruct α]
    (template : α)
    (dir : System.FilePath)
    : IO (α × α × Nat) := do
  let snapshot ← resolveSnapshot dir "OPTIMIZER_CURRENT"
  let src ← SafeTensors.Source.open (stateFile snapshot)
  let mu := TensorStruct.detach (← loadTree src "optim_mu" template)
  let nu := TensorStruct.detach (← loadTree src "optim_nu" template)
  let countStr ← IO.FS.readFile (snapshot / "optim_count.txt")
  let some count := countStr.trimAscii.toString.toNat?
    | throw <| IO.userError "Invalid optimizer step count"
  return (mu, nu, count)

/-- Check if optimizer state exists -/
def optimStateExists (dir : System.FilePath) : IO Bool := do
  let snapshot ← resolveSnapshot dir "OPTIMIZER_CURRENT"
  System.FilePath.pathExists (snapshot / "optim_count.txt")

/-- Atomically save model parameters, Adam moments, count, and metadata together.
Use this API when a training resume must observe one consistent optimizer step. -/
def saveTrainingCheckpoint [TensorStruct α] (params mu nu : α)
    (metadata : CheckpointMeta) (dir : System.FilePath) : IO Unit :=
  publishSnapshot dir "CURRENT" fun snapshot => do
    RawTensor.saveSafeTensors (stateFile snapshot)
      (namedLeaves params "param" ++ namedLeaves mu "optim_mu" ++ namedLeaves nu "optim_nu")
    saveCheckpointMeta metadata (snapshot / "meta.txt")

/-- Resolve the committed snapshot once before restoring all training state. -/
def loadTrainingCheckpoint [TensorStruct α] (template : α) (dir : System.FilePath) : IO (α × α × α × CheckpointMeta) := do
  let snapshot ← resolveSnapshot dir
  let metadata ← loadCheckpointMeta (snapshot / "meta.txt")
  let src ← SafeTensors.Source.open (stateFile snapshot)
  let params ← TensorStruct.makeLeafParams (← loadTree src "param" template)
  let mu := TensorStruct.detach (← loadTree src "optim_mu" template)
  let nu := TensorStruct.detach (← loadTree src "optim_nu" template)
  pure (params, mu, nu, metadata)

end Tyr.Checkpoint
