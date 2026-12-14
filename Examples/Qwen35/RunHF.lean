/-
  Examples/Qwen35/RunHF.lean

  Text generation demo for Qwen3.5/Qwen3.6 models resolved by local path or
  HuggingFace repo id.
-/
import Tyr.Model.Qwen35.Config
import Tyr.Model.Qwen35.ConfigIO
import Tyr.Model.Qwen35.Model
import Tyr.Model.Qwen35.Weights
import Tyr.Model.Qwen35.VLConfig
import Tyr.Model.Qwen35.VLConfigIO
import Tyr.Model.Qwen35.Multimodal
import Tyr.Model.Qwen35.Media
import Tyr.Model.Qwen35.VLWeights
import Tyr.Core.TensorStruct
import Tyr.Model.Qwen35.Tokenizer
import Examples.ModelRunner

open Tyr

variable {device : Device} {dtype visionDType : DType}
open Tyr.Inference
open Tyr.Qwen35
open Examples.ModelRunner

namespace Examples.Qwen35

structure Args where
  weights : WeightsArgs := {}
  device? : Option String := none
  prompt : String := "Give a concise definition of a dependent type."
  promptFile : Option System.FilePath := none
  imagePath : Option System.FilePath := none
  videoPath : Option System.FilePath := none
  batchSize : Nat := 1
  maxNewTokens : Nat := 32
  stream : Bool := false
  multimodal : Bool := false
  enableThinking : Bool := false
  debugIds : Bool := false
  showHelp : Bool := false

private partial def parseArgsLoop (xs : List String) (acc : Args) : IO Args := do
  if let some (rest, weights) := WeightsArgs.parse? xs acc.weights then
    return ← parseArgsLoop rest { acc with weights }
  match xs with
  | [] => pure acc
  | "--device" :: v :: rest => parseArgsLoop rest { acc with device? := some v }
  | "--prompt" :: v :: rest => parseArgsLoop rest { acc with prompt := v }
  | "--prompt-file" :: v :: rest => parseArgsLoop rest { acc with promptFile := some v }
  | "--image" :: v :: rest => parseArgsLoop rest { acc with imagePath := some v }
  | "--video" :: v :: rest => parseArgsLoop rest { acc with videoPath := some v }
  | "--batch-size" :: v :: rest => parseArgsLoop rest { acc with batchSize := (← parseNatArg "--batch-size" v) }
  | "--max-new-tokens" :: v :: rest => parseArgsLoop rest { acc with maxNewTokens := (← parseNatArg "--max-new-tokens" v) }
  | "--stream" :: rest => parseArgsLoop rest { acc with stream := true }
  | "--multimodal" :: rest => parseArgsLoop rest { acc with multimodal := true }
  | "--enable-thinking" :: rest => parseArgsLoop rest { acc with enableThinking := true }
  | "--debug-ids" :: rest => parseArgsLoop rest { acc with debugIds := true }
  | "--help" :: _ => parseArgsLoop [] { acc with showHelp := true }
  | x :: _ => throw <| IO.userError s!"Unknown argument: {x}"

private def parseArgs (xs : List String) : IO Args :=
  parseArgsLoop xs {}

private def printHelp : IO Unit := do
  IO.println "Usage: lake exe Qwen35RunHF [options]"
  for line in WeightsArgs.help do IO.println line
  IO.println "  --device <cpu|mps|cuda[:n]>  Execution device (required)"
  IO.println "  --prompt <text>              Prompt text"
  IO.println "  --prompt-file <path>         One prompt per non-empty line"
  IO.println "  --image <path>               Image file for multimodal generation"
  IO.println "  --video <path>               Video file for multimodal generation"
  IO.println "  --batch-size <n>             Prompts per decode batch (default: 1)"
  IO.println "  --max-new-tokens <n>         Number of tokens to generate"
  IO.println "  --stream                     Stream generated tokens per decode step"
  IO.println "  --multimodal                 Force multimodal model load (auto-enabled by --image/--video)"
  IO.println "  --enable-thinking            Use the Qwen3.5 thinking-enabled generation suffix"
  IO.println "  --debug-ids                  Print generated token ids alongside decoded text"
  IO.println "Examples:"
  IO.println "  lake exe Qwen35RunHF --device cpu --source tiny-random/qwen3.5 --stream"
  IO.println "  lake exe Qwen35RunHF --device cuda --source Qwen/Qwen3.5-0.8B --prompt \"Write one sentence about Lean.\""
  IO.println "  lake exe Qwen35RunHF --device cpu --source tiny-random/qwen3.5 --prompt-file prompts.txt --batch-size 4"

private def encodePromptToIds
    (tok : Tyr.Qwen35.Tokenizer.QwenTokenizer)
    (enableThinking : Bool)
    (prompt : String)
    : Array UInt64 :=
  let text :=
    if enableThinking then Tyr.Qwen35.Tokenizer.chatTemplateThinking prompt
    else Tyr.Qwen35.Tokenizer.chatTemplate prompt
  (Tyr.Qwen35.Tokenizer.encodeText tok text).map (fun t => t.toUInt64)

/-- A video's placeholder tokens: its time in seconds, one decimal, then its
    tokens between vision boundaries for every temporal group, all between vision
    boundaries, as transformers' `Qwen3VLProcessor` lays a video out. -/
structure VideoPrompt where
  timestamps : Array String
  tokensPerGroup : Nat

/-- `x ≥ 0` with one decimal, the tie between two tenths going to the even one,
    as Python's `f"{x:.1f}"` writes it. -/
private def formatTenths (x : Float) : String :=
  let scaled := x * 10.0
  let whole := scaled.floor
  let n := whole.toUInt64.toNat
  let fraction := scaled - whole
  let tenths := if fraction > 0.5 || (fraction == 0.5 && n % 2 == 1) then n + 1 else n
  s!"{tenths / 10}.{tenths % 10}"

private def visionPrefixIds (tok : Tyr.Qwen35.Tokenizer.QwenTokenizer) (cfg : VLConfig)
    (imageTokenCount : Nat) (video : Option VideoPrompt) : Array UInt64 :=
  Id.run do
    let start := cfg.vision_start_token_id.toUInt64
    let stop := cfg.vision_end_token_id.toUInt64
    let mut out : Array UInt64 := #[]
    if imageTokenCount > 0 then
      out := out.push start
      for _ in [:imageTokenCount] do out := out.push cfg.image_token_id.toUInt64
      out := out.push stop
    if let some v := video then
      out := out.push start
      for stamp in v.timestamps do
        out := out ++ (Tyr.Qwen35.Tokenizer.encodeText tok s!"<{stamp} seconds>").map (·.toUInt64)
        out := out.push start
        for _ in [:v.tokensPerGroup] do out := out.push cfg.video_token_id.toUInt64
        out := out.push stop
      out := out.push stop
    out

private def encodePromptToIdsMultimodal
    (tok : Tyr.Qwen35.Tokenizer.QwenTokenizer)
    (enableThinking : Bool)
    (cfg : VLConfig)
    (imageTokenCount : Nat) (video : Option VideoPrompt)
    (prompt : String)
    : Array UInt64 := Id.run do
  let userPrefixIds := (Tyr.Qwen35.Tokenizer.encodeText tok Tyr.Qwen35.Tokenizer.userPrefix).map (fun t => t.toUInt64)
  let promptIds := (Tyr.Qwen35.Tokenizer.encodeText tok prompt).map (fun t => t.toUInt64)
  let suffixText :=
    if enableThinking then Tyr.Qwen35.Tokenizer.assistantGenerationSuffixThinking
    else Tyr.Qwen35.Tokenizer.assistantGenerationSuffix
  let suffix := (Tyr.Qwen35.Tokenizer.encodeText tok suffixText).map (fun t => t.toUInt64)
  return userPrefixIds ++ (visionPrefixIds tok cfg imageTokenCount video) ++ promptIds ++ suffix

private def eosFromCfg (cfg : Config) : Array UInt32 :=
  match cfg.eos_token_id with
  | some id => #[id]
  | none => #[]

private def runTextBatches [DType.RealFloating dtype]
    (tok : Tyr.Qwen35.Tokenizer.QwenTokenizer)
    (cfg : Config)
    (model : Qwen35ForCausalLM (device := device) cfg dtype)
    (args : Args)
    (prompts : Array String)
    : IO Unit := do
  let eos := eosFromCfg cfg
  let buildBatch chunk := do
    let ⟨batch, ⟨seq, (inputIds, promptLens)⟩⟩ ←
      buildBatchInputWithEncoder cfg.vocab_size (← requirePadToken tok.padToken) chunk (fun p => pure (encodePromptToIds tok args.enableThinking p))
    pure ⟨batch, ⟨seq, (inputIds.to device, promptLens)⟩⟩
  let decodeBatch (promptLens : Array Nat) {b os : Nat} (ids : Indices #[b, os] cfg.vocab_size device) : IO (Array String) :=
    decodeGeneratedBatch promptLens ids (fun xs => Tyr.Qwen35.Tokenizer.decodeText tok xs)
  let runGen (b : Nat) {s : Nat} (ids : Indices #[b, s] cfg.vocab_size device) :=
    model.generate cfg ids args.maxNewTokens .greedy eos
  let runGenStream (b : Nat) {s : Nat} (ids : Indices #[b, s] cfg.vocab_size device) (cb : StreamCallback (device := device) b cfg.vocab_size) :=
    model.generateStream cfg ids cb args.maxNewTokens .greedy eos
  runGenerationBatches prompts args.batchSize args.maxNewTokens args.stream args.debugIds
    (prompts.size == 1) buildBatch runGen runGenStream decodeBatch
    (makeStreamCallback (fun x => Tyr.Qwen35.Tokenizer.decodeOne tok x))

private def runMultimodalBatches [DType.RealFloating dtype]
    (tok : Tyr.Qwen35.Tokenizer.QwenTokenizer)
    (cfg : VLConfig)
    (model : Qwen35ForConditionalGeneration (device := device) cfg dtype visionDType)
    (args : Args)
    (prompts : Array String)
    (imageTokenCount : Nat)
    (video : Option VideoPrompt)
    (imageFeatures videoFeatures : Option (Qwen35ForConditionalGeneration.VisualFeatures (device := device) cfg visionDType))
    : IO Unit := do
  let eos := eosFromCfg cfg.text_config
  let buildBatch chunk := do
    let enc := encodePromptToIdsMultimodal tok args.enableThinking cfg imageTokenCount video
    let ⟨batch, ⟨seq, (inputIds, promptLens)⟩⟩ ←
      buildBatchInputWithEncoder cfg.text_config.vocab_size (← requirePadToken tok.padToken) chunk (fun p => pure (enc p))
    pure ⟨batch, ⟨seq, (inputIds.to device, promptLens)⟩⟩
  let decodeBatch (promptLens : Array Nat) {b os : Nat} (ids : Indices #[b, os] cfg.text_config.vocab_size device) : IO (Array String) :=
    decodeGeneratedBatch promptLens ids (fun xs => Tyr.Qwen35.Tokenizer.decodeText tok xs)
  let runGen (b : Nat) {s : Nat} (ids : Indices #[b, s] cfg.text_config.vocab_size device) :=
    model.generate cfg ids args.maxNewTokens .greedy eos imageFeatures videoFeatures
  let runGenStream (b : Nat) {s : Nat} (ids : Indices #[b, s] cfg.text_config.vocab_size device) (cb : StreamCallback (device := device) b cfg.text_config.vocab_size) :=
    model.generateStream cfg ids cb args.maxNewTokens .greedy eos imageFeatures videoFeatures
  runGenerationBatches prompts args.batchSize args.maxNewTokens args.stream args.debugIds
    (prompts.size == 1) buildBatch runGen runGenStream decodeBatch
    (makeStreamCallback (fun x => Tyr.Qwen35.Tokenizer.decodeOne tok x))

def runMain (argv : List String) : IO UInt32 := do
  let args ← parseArgs argv
  if args.showHelp then
    printHelp
    return 0

  let some deviceName := args.device? | throw (IO.userError "missing --device <cpu|mps|cuda[:n]>")
  let device ← Device.acquireNamed deviceName
  let hasMedia := args.imagePath.isSome || args.videoPath.isSome
  let useMultimodal := args.multimodal || hasMedia
  if hasMedia && !args.multimodal then
    IO.println "Info: enabling multimodal mode because --image/--video was provided."
  let modelDir ← args.weights.resolve
  IO.println s!"Model directory: {modelDir}"
  IO.println s!"Using device: {deviceToString device}"

  let tok ← Tyr.Qwen35.Tokenizer.loadTokenizer modelDir
  let prompts ← loadPrompts args.promptFile args.prompt

  if useMultimodal then
    let cfg ← VLConfig.loadFromPretrainedDir modelDir {}
    let ⟨_textDType, visionDType, model⟩ ←
      Qwen35ForConditionalGeneration.load modelDir cfg device
    let mut imageTokens := 0
    let mut imageFeatures := none
    if let some path := args.imagePath then
      IO.println s!"Loading image patches from {path}..."
      let patches ← Media.loadImagePatches cfg path
      let features ← model.getImageFeatures cfg ((patches.pixels.castDType visionDType).to device)
        #[(patches.rows, patches.cols)]
      imageTokens := features.tokens
      imageFeatures := some features
    let mut video := none
    let mut videoFeatures := none
    if let some path := args.videoPath then
      IO.println s!"Loading video patches from {path}..."
      let patches ← Media.loadVideoPatches cfg path
      let features ← model.getVideoFeatures cfg ((patches.pixels.castDType visionDType).to device)
        #[(patches.temporal, patches.rows, patches.cols)]
      let merge := cfg.vision_config.spatial_merge_size.val
      video := some { timestamps := patches.timestamps.map formatTenths
                      tokensPerGroup := patches.rows * patches.cols / (merge * merge) }
      videoFeatures := some features
    if !hasMedia then
      IO.println "Warning: --multimodal enabled but no --image or --video provided; running text-only path."
    runMultimodalBatches tok cfg model args prompts imageTokens video imageFeatures videoFeatures
  else
    let cfg ← Config.loadFromPretrainedDir modelDir Config.qwen35_9B
    let ⟨_dtype, model⟩ ← Qwen35ForCausalLM.load modelDir cfg device
    runTextBatches tok cfg model args prompts

  pure 0

end Examples.Qwen35

def main (argv : List String) : IO UInt32 :=
  Examples.Qwen35.runMain argv
