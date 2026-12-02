/-
  Examples/NanoChat/RunChatEval.lean

  The `NanoChatEval` executable: `scripts/chat_eval.py`. Unlike upstream, the
  compute dtype is `NANOCHAT_DTYPE` or Float32.
-/
import Examples.NanoChat.ChatEval
import Examples.NanoChat.Checkpoint
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Tyr.Lib.Train.Pipeline

namespace Examples.NanoChat.RunChatEval

open Tyr Tyr.Tokenizer Examples.NanoChat

structure Options where
  source : Checkpoint.Source
  tasks : List String
  settings : ChatEval.Settings
  modelTag : Option String
  step : Option Nat
  device : Option DeviceKind

def options : List String :=
  ["source", "task-name", "temperature", "max-new-tokens", "num-samples", "top-k", "batch-size", "model-tag", "step",
   "max-problems", "device-type"]

def short : List (String × String) :=
  [("-i", "source"), ("-a", "task-name"), ("-t", "temperature"), ("-m", "max-new-tokens"), ("-n", "num-samples"),
   ("-k", "top-k"), ("-b", "batch-size"), ("-g", "model-tag"), ("-s", "step"), ("-x", "max-problems")]

private def positive (name : String) (n : Nat) : Except String PosNat :=
  if h : 0 < n then pure ⟨n, h⟩ else throw s!"--{name} must be positive"

def Options.parse (argv : List String) : Except String Options := do
  let a ← Cli.parse argv options short
  let some source := Checkpoint.Source.ofString? (a.string "source" "")
    | throw "--source: one of base, sft, rl is required"
  let names := a.string "task-name" ""
  let tasks := if names.isEmpty then ChatEval.tasks.map (·.1) else names.splitOn "|"
  let topK ← a.int "top-k" 50
  let maxProblems ← a.int "max-problems" (-1)
  let step ← a.int "step" (-1)
  let tag := a.string "model-tag" ""
  let device ← a.deviceType
  pure {
    source, tasks, modelTag := if tag.isEmpty then none else some tag
    step := if step ≥ 0 then some step.toNat else none, device
    settings := {
      batchSize := ← positive "batch-size" (← a.nat "batch-size" 8)
      numSamples := ← positive "num-samples" (← a.nat "num-samples" 1)
      maxNewTokens := ← a.nat "max-new-tokens" 512, temperature := ← a.float "temperature" 0.0
      topK := if h : 0 < topK.toNat then some ⟨topK.toNat, h⟩ else none
      maxProblems := if maxProblems ≥ 0 then some maxProblems.toNat else none } }

def evaluate {cfg : GPT.Config} {dtype : DType} {device : Device} [GPT.Compute dtype]
    [DType.ConstantSupported dtype device] (o : Options) (model : GPT.GPT (device := device) cfg dtype)
    (tok : BPETokenizer) (base : System.FilePath) (rank world : Nat) : IO Unit := do
  let print0 (s : String) : IO Unit := if rank == 0 then IO.println s else pure ()
  let rope ← cfg.rope device
  let mut results : List (String × Float) := []
  for name in o.tasks do
    let outcomes ← ChatEval.evaluate model rope tok (← ChatEval.load base name) o.settings rank world
    let acc ← ChatEval.accuracy outcomes device
    print0 s!"{name} accuracy: {100.0 * acc}%"
    results := results ++ [(name, acc)]
  if ChatEval.tasks.all (fun (t, _) => results.lookup t |>.isSome) then
    print0 s!"ChatCORE metric: {ChatEval.chatCore results}"

def run (o : Options) : IO Unit := Train.Pipeline.withTorchrun fun launch => do
  let kind ← match o.device with
    | some d => pure d
    | none => Cli.autodetect
  let device ← Train.Pipeline.acquireTrainingDevice kind launch.localRank (launch.worldSize > 1)
  let base ← Data.baseDir
  let (dir, step) ← Checkpoint.locate base o.source o.modelTag o.step
  let cfg := (← Checkpoint.loadMeta dir step).modelConfig
  let tok ← Tokenizer.load (base / "tokenizer" / "tokenizer.tiktoken")
  match (← IO.getEnv "NANOCHAT_DTYPE").getD "float32" with
  | "float32" => evaluate o (← Checkpoint.loadModel dir step cfg .Float32 device) tok base launch.rank launch.worldSize
  | "bfloat16" =>
    if device == .CPU then evaluate o (← Checkpoint.loadModel dir step cfg .BFloat16 .CPU) tok base launch.rank launch.worldSize
    else throw <| IO.userError "the KV cache allocates bfloat16 on the CPU only"
  | other => throw <| IO.userError s!"NANOCHAT_DTYPE: '{other}' is neither float32 nor bfloat16"

end Examples.NanoChat.RunChatEval

def main (argv : List String) : IO UInt32 := do
  match Examples.NanoChat.RunChatEval.Options.parse argv with
  | .ok o =>
    Examples.NanoChat.RunChatEval.run o
    pure 0
  | .error e =>
    IO.eprintln e
    pure 2
