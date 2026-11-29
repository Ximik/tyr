/-
  Examples/Qwen25Omni/RunHF.lean

  Text generation demo for Qwen2.5-Omni thinker checkpoints (3B/7B),
  resolved by local path or HuggingFace repo id.
-/
import Tyr.IO.Hub
import Tyr.Model.Qwen25Omni.Config
import Tyr.Model.Qwen25Omni.ConfigIO
import Tyr.Model.Qwen25Omni.Weights
import Tyr.Core.TensorStruct
import Tyr.Model.Qwen.Tokenizer
import Examples.ModelRunner

open Tyr

variable {device : Device}
open Tyr.Qwen25Omni
open Examples.ModelRunner

namespace Examples.Qwen25Omni

structure Args where
  source : String := "Qwen/Qwen2.5-Omni-3B"
  revision : String := "main"
  cacheDir : String := Hub.defaultCacheDir
  device? : Option String := none
  prompt : String := "Give a concise definition of a dependent type."
  promptFile : Option String := none
  batchSize : Nat := 1
  maxNewTokens : Nat := 64
  showHelp : Bool := false

private partial def parseArgsLoop (xs : List String) (acc : Args) : IO Args := do
  match xs with
  | [] => pure acc
  | "--source" :: v :: rest => parseArgsLoop rest { acc with source := v }
  | "--revision" :: v :: rest => parseArgsLoop rest { acc with revision := v }
  | "--cache-dir" :: v :: rest => parseArgsLoop rest { acc with cacheDir := v }
  | "--device" :: v :: rest => parseArgsLoop rest { acc with device? := some v }
  | "--prompt" :: v :: rest => parseArgsLoop rest { acc with prompt := v }
  | "--prompt-file" :: v :: rest => parseArgsLoop rest { acc with promptFile := some v }
  | "--batch-size" :: v :: rest => parseArgsLoop rest { acc with batchSize := (← parseNatArg "--batch-size" v) }
  | "--max-new-tokens" :: v :: rest => parseArgsLoop rest { acc with maxNewTokens := (← parseNatArg "--max-new-tokens" v) }
  | "--help" :: _ => parseArgsLoop [] { acc with showHelp := true }
  | x :: _ => throw <| IO.userError s!"Unknown argument: {x}"

private def parseArgs (xs : List String) : IO Args :=
  parseArgsLoop xs {}

private def printHelp : IO Unit := do
  IO.println "Usage: lake exe Qwen25OmniRunHF [options]"
  IO.println "  --source <path-or-repo>      Local model dir or HF repo id (default: Qwen/Qwen2.5-Omni-3B)"
  IO.println "  --revision <rev>             HF revision/branch/tag (default: main)"
  IO.println "  --cache-dir <path>           Local cache for downloaded files"
  IO.println "  --device <cpu|mps|cuda[:n]>  Execution device (required)"
  IO.println "  --prompt <text>              Prompt text"
  IO.println "  --prompt-file <path>         One prompt per non-empty line"
  IO.println "  --batch-size <n>             Prompts per decode batch (default: 1)"
  IO.println "  --max-new-tokens <n>         Number of tokens to generate"
  IO.println "Examples:"
  IO.println "  lake exe Qwen25OmniRunHF --device cuda --source Qwen/Qwen2.5-Omni-3B --prompt \"Hello\""
  IO.println "  lake exe Qwen25OmniRunHF --device cuda --source Qwen/Qwen2.5-Omni-7B --prompt-file prompts.txt --batch-size 2"

private def encodePromptToIds
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (prompt : String)
    : Array UInt64 :=
  let text := Tyr.Qwen.Tokenizer.chatTemplate prompt
  (Tyr.Tokenizer.ByteLevelBPETokenizer.encodeText tok text).map (fun t => t.toUInt64)

private def defaultConfigForSource (source : String) : Config :=
  if source.contains "-7B" then Config.qwen25omni_7B
  else Config.qwen25omni_3B

private def runBatches
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (model : Qwen25OmniForCausalLM (device := device) cfg)
    (args : Args)
    (prompts : Array String)
    : IO Unit := do
  let eos : Array UInt32 := #[]
  let buildBatch chunk := do
    let ⟨batch, ⟨seq, (inputIds, promptLens)⟩⟩ ←
      buildBatchInput tok.padToken.toUInt64 chunk (encodePromptToIds tok)
    pure ⟨batch, ⟨seq, (inputIds.to device, promptLens)⟩⟩
  let decodeBatch (promptLens : Array Nat) {b os : Nat} (ids : Tensor { shape := #[b, os], dtype := .Int64, device := device }) : IO (Array String) :=
    decodeGeneratedBatch promptLens ids (fun xs => Tyr.Tokenizer.ByteLevelBPETokenizer.decodeText tok xs)
  let runGen (b : Nat) {s : Nat} (ids : Tensor { shape := #[b, s], dtype := .Int64, device := device }) :=
    model.generateGreedy ids args.maxNewTokens eos
  runGreedyBatches prompts args.batchSize args.maxNewTokens (prompts.size == 1)
    buildBatch runGen decodeBatch

def runMain (argv : List String) : IO UInt32 := do
  let args ← parseArgs argv
  if args.showHelp then
    printHelp
    return 0

  let some deviceName := args.device? | throw (IO.userError "missing --device <cpu|mps|cuda[:n]>")
  let device ← Device.acquireNamed deviceName
  let modelDir ← Hub.resolvePretrainedDir args.source {
    revision := args.revision
    cacheDir := args.cacheDir
    includeTokenizer := true
  }
  IO.println s!"Resolved model dir: {modelDir}"
  IO.println s!"Using device: {deviceToString device}"

  let tok ← Tyr.Tokenizer.ByteLevelBPETokenizer.load modelDir
  let prompts ← loadPrompts args.promptFile args.prompt

  let cfgDefaults := defaultConfigForSource args.source
  let cfg ← Config.loadFromPretrainedDir modelDir cfgDefaults
  let model ← Qwen25OmniForCausalLM.load modelDir cfg (device := device)

  runBatches tok model args prompts
  pure 0

end Examples.Qwen25Omni

def main (argv : List String) : IO UInt32 :=
  Examples.Qwen25Omni.runMain argv
