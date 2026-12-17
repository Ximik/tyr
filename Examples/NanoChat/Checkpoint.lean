/-
  Examples/NanoChat/Checkpoint.lean

  nanochat's checkpoints (`nanochat/checkpoint_manager.py`) in tyr's formats:
  in a checkpoint directory, step `s` (six digits) has the model as
  `model_s.safetensors` under upstream's `state_dict` names, the metadata as
  `meta_s.json` with upstream's keys, and each rank's optimizer state in
  `optim_s_rank<r>/` with `schedule.json`, the learning rate multiplier, Muon
  momentum and weight decay the optimizer last stepped with (upstream keeps
  them in its param groups). The AdamW step counts are not stored: every
  AdamW parameter has taken one step per optimizer step.
-/
import Examples.NanoChat.GPT
import Examples.NanoChat.Optim
import Tyr.Lib.Checkpoint.Snapshot
import Tyr.IO.SafeTensors.File
import Tyr.Lib.Data.Loader
import Tyr.Lib.Text.Decimal

namespace Examples.NanoChat.Checkpoint

open Lean Tyr Tyr.Text.Decimal Examples.NanoChat

def stepName (step : Nat) : String :=
  let s := toString step
  "".pushn '0' (6 - s.length) ++ s

def modelPath (dir : System.FilePath) (step : Nat) : System.FilePath := dir / s!"model_{stepName step}.safetensors"
def metaPath (dir : System.FilePath) (step : Nat) : System.FilePath := dir / s!"meta_{stepName step}.json"
def optimDir (dir : System.FilePath) (step rank : Nat) : System.FilePath := dir / s!"optim_{stepName step}_rank{rank}"

/-- The training loop's state besides the step (`loop_state`). -/
structure LoopState where
  minValBpb : Option Float
  smoothTrainLoss : Float
  totalTrainingTime : Float

/-- What base training records besides the model: its batch shape and where
to resume. -/
structure TrainState where
  deviceBatchSize : Nat
  maxSeqLen : Nat
  totalBatchSize : Nat
  dataloader : Option Data.Loader.DocumentPosition
  loop : LoopState

structure Meta where
  step : Nat
  valBpb : Option Float
  modelConfig : GPT.Config
  userConfig : Json
  /-- Absent from SFT and RL checkpoints. -/
  train : Option TrainState := none

private def optFloat : Option Float → Except String Json
  | some x => floatJson x
  | none => pure Json.null

def Meta.toJson (m : Meta) : Except String Json := do
  let common := [("step", Lean.toJson m.step), ("val_bpb", ← optFloat m.valBpb),
    ("model_config", m.modelConfig.toJson), ("user_config", m.userConfig)]
  let train ← match m.train with
    | none => pure []
    | some t => pure [
      ("device_batch_size", Lean.toJson t.deviceBatchSize), ("max_seq_len", Lean.toJson t.maxSeqLen),
      ("total_batch_size", Lean.toJson t.totalBatchSize),
      ("dataloader_state_dict", match t.dataloader with
        | some p => Json.mkObj [("pq_idx", Lean.toJson p.file), ("rg_idx", Lean.toJson p.rowGroup),
                                ("epoch", Lean.toJson p.epoch)]
        | none => Json.null),
      ("loop_state", Json.mkObj [("min_val_bpb", ← optFloat t.loop.minValBpb),
        ("smooth_train_loss", ← floatJson t.loop.smoothTrainLoss),
        ("total_training_time", ← floatJson t.loop.totalTrainingTime)])]
  pure (Json.mkObj (common ++ train))

private def optFloat? (j : Json) (key : String) : Except String (Option Float) :=
  match j.getObjVal? key with
  | .ok Json.null | .error _ => pure none
  | .ok v => some <$> fromJson? v

private def TrainState.ofJson? (j : Json) : Except String TrainState := do
  let loop ← j.getObjVal? "loop_state"
  let dataloader ← match j.getObjVal? "dataloader_state_dict" with
    | .ok Json.null | .error _ => pure none
    | .ok d => pure (some { file := ← d.getObjValAs? Nat "pq_idx", rowGroup := ← d.getObjValAs? Nat "rg_idx",
                            epoch := (d.getObjValAs? Nat "epoch").toOption.getD 1 })
  pure {
    deviceBatchSize := ← j.getObjValAs? Nat "device_batch_size", maxSeqLen := ← j.getObjValAs? Nat "max_seq_len"
    totalBatchSize := ← j.getObjValAs? Nat "total_batch_size", dataloader
    loop := { minValBpb := ← optFloat? loop "min_val_bpb", smoothTrainLoss := ← loop.getObjValAs? Float "smooth_train_loss"
              totalTrainingTime := ← loop.getObjValAs? Float "total_training_time" } }

/-- A checkpoint's metadata; base training's fields are read when `loop_state` is present. -/
def Meta.ofJson? (j : Json) : Except String Meta := do
  pure {
    step := ← j.getObjValAs? Nat "step", valBpb := ← optFloat? j "val_bpb"
    modelConfig := ← GPT.Config.ofJson? (← j.getObjVal? "model_config")
    userConfig := (j.getObjVal? "user_config").toOption.getD Json.null
    train := ← match j.getObjVal? "loop_state" with
      | .ok _ => some <$> TrainState.ofJson? j
      | .error _ => pure none }

def scheduleToJson (s : Optim.Schedule) : Except String Json := do
  pure <| Json.mkObj [("lr_multiplier", ← floatJson s.lrMultiplier), ("muon_momentum", ← floatJson s.muonMomentum),
    ("muon_weight_decay", ← floatJson s.muonWeightDecay)]

def scheduleOfJson? (j : Json) : Except String Optim.Schedule := do
  pure { lrMultiplier := ← j.getObjValAs? Float "lr_multiplier", muonMomentum := ← j.getObjValAs? Float "muon_momentum"
         muonWeightDecay := ← j.getObjValAs? Float "muon_weight_decay" }

/-- The model and the metadata. -/
def saveModel {cfg : GPT.Config} {dtype : DType} {device : Device} (dir : System.FilePath)
    (model : GPT.GPT (device := device) cfg dtype) (m : Meta) : IO Unit := do
  IO.FS.createDirAll dir
  RawTensor.saveSafeTensors (modelPath dir m.step).toString
    (model.namedTensors.map fun (n, t) => (n, RawTensor.toDevice t .CPU))
  IO.FS.writeFile (metaPath dir m.step) (← IO.ofExcept m.toJson).pretty

/-- Rank 0 writes the model and the metadata; every rank writes its optimizer
state and `sched`, what the optimizer last stepped with. -/
def save {cfg : GPT.Config} {sh : Optim.Sharding cfg} {dtype : DType} {device : Device} (dir : System.FilePath)
    (model : GPT.GPT (device := device) cfg dtype) (state : Optim.State (device := device) cfg sh dtype)
    (sched : Optim.Schedule) (m : Meta) : IO Unit := do
  IO.FS.createDirAll dir
  if sh.rank == 0 then saveModel dir model m
  Checkpoint.saveParams state (optimDir dir m.step sh.rank).toString "optim"
  IO.FS.writeFile (optimDir dir m.step sh.rank / "schedule.json") (← IO.ofExcept (scheduleToJson sched)).compress

def loadMeta (dir : System.FilePath) (step : Nat) : IO Meta := do
  IO.ofExcept (Meta.ofJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile (metaPath dir step)))))

def loadModel (dir : System.FilePath) (step : Nat) (cfg : GPT.Config) (dtype : DType) [DType.Numeric dtype]
    (device : Device) :
    IO (GPT.GPT (device := device) cfg dtype) := do
  GPT.GPT.load (← SafeTensors.Source.open (modelPath dir step).toString) cfg dtype device

/-- This rank's optimizer state, shaped like `template`, with every AdamW step
count `steps`, and the schedule it last stepped with. -/
def loadOptim {cfg : GPT.Config} {sh : Optim.Sharding cfg} {dtype : DType} {device : Device} (dir : System.FilePath)
    (step : Nat) (template : Optim.State (device := device) cfg sh dtype) (steps : Nat) :
    IO (Optim.State (device := device) cfg sh dtype × Optim.Schedule) := do
  let state ← Checkpoint.loadParams template (optimDir dir step sh.rank).toString "optim" (asParameters := false)
  let sched ← IO.ofExcept (scheduleOfJson? (← IO.ofExcept (Json.parse
    (← IO.FS.readFile (optimDir dir step sh.rank / "schedule.json")))))
  pure (state.withAdamSteps steps, sched)

/-- The checkpoints `checkpoint_manager.load_model` reads. -/
inductive Source where
  | base
  | sft
  | rl

def Source.ofString? : String → Option Source
  | "base" => some .base
  | "sft" => some .sft
  | "rl" => some .rl
  | _ => none

def Source.dirName : Source → String
  | .base => "base_checkpoints"
  | .sft => "chatsft_checkpoints"
  | .rl => "chatrl_checkpoints"

/-- The depth of a model tag that `re.match(r"d(\d+)")` accepts. -/
private def tagDepth? (tag : String) : Option Nat :=
  if !tag.startsWith "d" then none else
  let digits := ((tag.drop 1).takeWhile Char.isDigit).toString
  digits.toNat?

/-- `find_largest_model`: the subdirectory `d<n>…` with the largest `n`, else
the most recently modified one. -/
def largestModel (dir : System.FilePath) : IO String := do
  let mut tags : Array (String × IO.FS.SystemTime) := #[]
  for e in ← dir.readDir do
    if ← e.path.isDir then tags := tags.push (e.fileName, (← e.path.metadata).modified)
  if tags.isEmpty then throw <| IO.userError s!"no checkpoints in {dir}"
  let depths := tags.filterMap fun (t, _) => (tagDepth? t).map (·, t)
  match depths.foldl (fun best c => match best with
      | some b => if c.1 > b.1 then some c else some b
      | none => some c) none with
  | some (_, t) => pure t
  | none =>
    let newest := tags.foldl (fun b c => if c.2 > b.2 then c else b) tags[0]!
    pure newest.1

/-- The largest step with a model file in `dir`. -/
def lastStep (dir : System.FilePath) : IO Nat := do
  let entries ← dir.readDir
  let steps := entries.filterMap fun e =>
    let n := e.fileName
    if n.startsWith "model_" && n.endsWith ".safetensors" then ((n.drop 6).dropEnd 12).toString.toNat? else none
  match steps.foldl (fun acc s => some (max s (acc.getD s))) none with
  | some s => pure s
  | none => throw <| IO.userError s!"no checkpoints in {dir}"

/-- `load_model_from_dir`'s checkpoint directory and step: the largest model
without a tag, its last step without a step. -/
def locate (base : System.FilePath) (source : Source) (tag : Option String) (step : Option Nat) :
    IO (System.FilePath × Nat) := do
  let root := base / source.dirName
  let dir := root / (← match tag with
    | some t => pure t
    | none => largestModel root)
  pure (dir, ← match step with
    | some s => pure s
    | none => lastStep dir)

end Examples.NanoChat.Checkpoint
