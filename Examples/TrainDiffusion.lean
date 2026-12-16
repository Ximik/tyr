/-
  Diffusion Training Script

  Train a tiny discrete diffusion model on Shakespeare text.
  Uses masked diffusion with bidirectional attention.
-/
import Tyr
import Examples.Diffusion.Diffusion
import Examples.Diffusion.DiffusionSchedule
import Examples.Diffusion.DiffusionTrain
import Examples.Diffusion.DiffusionCheckpoint

namespace Examples.TrainDiffusion

open Tyr
open Examples.Diffusion
open Examples.Diffusion.Train
open Examples.Diffusion.Checkpoint

-- ANSI escape codes for TUI animation
def ansiReset : String := "\x1b[0m"
def ansiGreen : String := "\x1b[32m"
def ansiYellow : String := "\x1b[33m"
def ansiRed : String := "\x1b[31m"
def ansiBgGreen : String := "\x1b[42m"
def ansiBgYellow : String := "\x1b[43m"
def ansiBgRed : String := "\x1b[41m"
def ansiDim : String := "\x1b[2m"
def ansiClearLine : String := "\x1b[2K"
def ansiMoveUp (n : Nat) : String := s!"\x1b[{n}A"
def ansiHideCursor : String := "\x1b[?25l"
def ansiShowCursor : String := "\x1b[?25h"

-- ASCII encoding/decoding (simple, like tiny-diffusion)
-- Vocab is 0-127 where 0 is reserved as [MASK] token
def asciiEncode (s : String) : Array Int64 :=
  s.toList.toArray.map fun c =>
    let code := c.toNat
    if code < 128 then code.toInt64 else 127  -- clamp to ASCII

def asciiDecode (tokens : Array Int64) : String :=
  String.ofList <| tokens.toList.map fun t =>
    let code := t.toUInt64.toNat
    if code == 0 then '[' -- Show mask token as [
    else if code < 128 then Char.ofNat code
    else '?'

/-- Convert tensor to array for decoding -/
def tensorToArray {n vocab : Nat} (t : Tokens #[n] vocab) : IO (Array Int64) := do
  return (t.toFinArray).map (·.val.toInt64)

/-- Render mask with confidence-based background color -/
def renderMask (conf : Float) : String :=
  let bg := if conf > 0.7 then ansiBgGreen
            else if conf > 0.4 then ansiBgYellow
            else ansiBgRed
  s!"{bg}{ansiDim}█{ansiReset}"

/-- Render decoded char with confidence-based foreground color -/
def renderChar (c : Char) (conf : Float) : String :=
  let fg := if conf > 0.7 then ansiGreen
            else if conf > 0.4 then ansiYellow
            else ansiRed
  s!"{fg}{c}{ansiReset}"

/-- Progress bar -/
def progressBar (current total : Nat) (width : Nat := 30) : String :=
  let filled := current * width / total
  let bar := String.ofList (List.replicate filled '=') ++ ">" ++
             String.ofList (List.replicate (width - filled) ' ')
  s!"[{bar}]"

/-- Animated generation of multiple blocks in sequence with continuity.
    Each block uses the last `overlap` tokens from the previous block as context,
    creating a continuous stream of text across blocks.
-/
def sampleAnimatedMultiple {cfg : Config}
    (params : DiffusionParams cfg)
    (rotaryCache : RotaryCache cfg.seq_len cfg.half_head_dim)
    (numBlocks : Nat)
    (k : Nat)
    (hk : k ≤ cfg.seq_len)
    (temperature : Float := 0.8)
    (frameDelay : Nat := 100)
    (prompt : String := "")
    (displayWidth : Nat := 70)
    (overlap : Nat := 32)  -- tokens carried from previous block for continuity
    : IO (Array String) := do
  let mut results := #[]
  let mut carryoverTokens : Array Int64 := #[]  -- tokens to carry to next block

  -- Encode initial prompt
  let initialPrompt := asciiEncode prompt

  for blockIdx in [:numBlocks] do
    -- Print block header
    IO.println ""
    IO.println s!"{ansiGreen}━━━ Generating Block {blockIdx + 1}/{numBlocks} ━━━{ansiReset}"
    if blockIdx > 0 then
      IO.println s!"{ansiDim}(continuing from previous block with {carryoverTokens.size} tokens){ansiReset}"
    IO.println ""

    -- Calculate display dimensions
    let textLen := min cfg.seq_len.val displayWidth
    let numTextLines := (textLen + displayWidth - 1) / displayWidth
    let totalLines := 1 + numTextLines

    -- Reserve space
    for _ in [:totalLines] do
      IO.println ""

    IO.print ansiHideCursor
    (← IO.getStdout).flush

    -- Start with all masks
    let mut x := Indices.full #[1, cfg.seq_len] cfg.mask_token_id

    -- Determine context tokens for this block
    let contextTokens := if blockIdx == 0 then
      initialPrompt  -- First block uses the user prompt
    else
      carryoverTokens  -- Subsequent blocks use carryover from previous

    -- Set context tokens at the beginning (these provide continuity)
    let contextLen := min contextTokens.size cfg.seq_len
    for i in [:contextLen] do
      let tok := (contextTokens[i]!).toInt.toNat
      let ⟨htok⟩ ← if h : tok < cfg.vocab_size then pure (PLift.up h) else
        throw <| IO.userError s!"context token {tok} outside the vocabulary of {cfg.vocab_size}"
      let tokenTensor := Indices.full #[1, cfg.seq_len] (⟨tok, htok⟩ : Fin cfg.vocab_size)
      let positions := Tensor.arange cfg.seq_len
      let posMask := Tensor.eqScalar positions i.toInt64
      let posMaskBatch := Tensor.broadcastTo (Tensor.unsqueeze posMask 0) #[1, cfg.seq_len]
      x := Indices.whereSelect posMaskBatch tokenTensor x

    let mut maskedPositions := getMaskedPositions' x cfg.mask_token_id

    for step in [:cfg.diffusion_steps] do
      if !(Tensor.any maskedPositions) then break

      let tVal := cfg.diffusion_steps - 1 - step
      let t := Indices.full #[1] (⟨tVal, by have := cfg.diffusion_steps.property; omega⟩ : Fin cfg.diffusion_steps)

      let logits := forward params x t rotaryCache
      let probs := Tensor.softmax (logits / temperature)
      let (confidences, predictedTokens) := Tensor.maxLast3d probs cfg.vocab_size.property

      -- Extract arrays for display
      let tokensArr ← tensorToArray (x.reshape #[cfg.seq_len])
      let confArr := (Tensor.reshape confidences #[cfg.seq_len]).toFloatArray

      let remaining := tokensArr.foldl (fun acc t =>
        if t == cfg.mask_token_id.val.toInt64 then acc + 1 else acc) 0

      let mut textChars := ""
      for i in [:textLen] do
        let tok := tokensArr[i]!
        let conf := confArr[i]!
        -- Highlight context tokens differently
        let isContext := i < contextLen
        if tok == cfg.mask_token_id.val.toInt64 then
          textChars := textChars ++ renderMask conf
        else
          let c := Char.ofNat tok.toUInt64.toNat
          if c.toNat >= 32 && c.toNat < 127 then
            if isContext then
              textChars := textChars ++ s!"{ansiDim}{c}{ansiReset}"  -- dim for context
            else
              textChars := textChars ++ renderChar c conf
          else if c.toNat == 10 then
            textChars := textChars ++ s!"{ansiDim}↵{ansiReset}"
          else
            textChars := textChars ++ s!"{ansiDim}·{ansiReset}"

      -- Move up and render
      IO.print (ansiMoveUp totalLines)

      let header := s!"{ansiClearLine}Block {blockIdx + 1}/{numBlocks} | Step {step}/{cfg.diffusion_steps}  " ++
                    progressBar step cfg.diffusion_steps 20 ++
                    s!"  {remaining} remaining"
      IO.println header

      IO.print ansiClearLine
      IO.println textChars

      for _ in [:totalLines - 2] do
        IO.print ansiClearLine
        IO.println ""

      (← IO.getStdout).flush
      IO.sleep frameDelay.toUInt32

      -- Update tokens
      let negInf := Tensor.full #[1, cfg.seq_len] (-1e10)
      let maskedConf := Tensor.whereSelect maskedPositions confidences negInf
      let (_, topkIdx) := Tensor.topKLast2d maskedConf k hk
      let selectMask := Tensor.scatter2d (Tensor.zeros #[1, cfg.seq_len]) 1
                          topkIdx (Tensor.ones #[1, k])
      let finalMask := Tensor.logicalAnd (Tensor.lt (Tensor.zeros #[1, cfg.seq_len]) selectMask) maskedPositions
      x := Indices.whereSelect finalMask predictedTokens x
      maskedPositions := getMaskedPositions' x cfg.mask_token_id

    IO.print ansiShowCursor
    (← IO.getStdout).flush

    -- Decode result
    let genFlat := x.reshape #[cfg.seq_len]
    let genArr ← tensorToArray genFlat

    -- Extract the NEW content (excluding context that came from previous block)
    let newContent := if blockIdx == 0 then
      genArr  -- First block: include everything
    else
      genArr.extract contextLen genArr.size  -- Skip the carryover context

    let text := asciiDecode newContent
    results := results.push text

    -- Extract last `overlap` tokens for next block's context
    let overlapStart := genArr.size - overlap
    carryoverTokens := genArr.extract overlapStart genArr.size

    -- Show final result for this block
    IO.println ""
    IO.println s!"{ansiDim}Completed block {blockIdx + 1} ({newContent.size} new tokens):{ansiReset}"
    IO.println text

  return results

/-- Train diffusion model with validation -/
def runTrainingWithVal {nTrain nVal : Nat}
    (modelCfg : Config) (trainCfg : TrainConfig)
    (trainData : Tokens #[nTrain] modelCfg.vocab_size) (valData : Tokens #[nVal] modelCfg.vocab_size)
    : IO (DiffusionParams modelCfg) := do
  IO.println ""
  IO.println "Initializing diffusion model..."
  let params ← DiffusionParams.init modelCfg

  -- Initialize optimizer state
  let opt := Optim.adamw (lr := trainCfg.learningRate) (weight_decay := trainCfg.weightDecay)
  let optState := opt.init params

  -- Initialize mask schedule
  let schedule := MaskedDiffusionSchedule.init modelCfg.diffusion_steps modelCfg.mask_token_id modelCfg.context_len

  -- Initialize rotary cache (exact seq_len to avoid slice2d issues)
  let rotaryCache ← RotaryCache.init modelCfg.seq_len modelCfg.half_head_dim

  IO.println s!"Model initialized with {modelCfg.n_layer} layers, {modelCfg.n_embd} embedding dim"
  IO.println s!"Diffusion steps: {modelCfg.diffusion_steps}, context_len: {modelCfg.context_len}"
  IO.println ""

  -- Train with validation
  let (finalParams, _bestValLoss) ← trainLoop trainCfg params optState schedule trainData valData rotaryCache

  IO.println ""
  return finalParams

/-- Train on random data for testing -/
def runTrainingRandom (modelCfg : Config) (trainCfg : TrainConfig) : IO (DiffusionParams modelCfg) := do
  IO.println ""
  IO.println "Using random tokens for testing..."
  let numTokens : Nat := 50000
  -- Generate random tokens (1-127, avoiding 0 which is mask)
  let vocab := modelCfg.vocab_size.val
  let ⟨hVocab⟩ ← if h : (1 : Int64) < vocab.toInt64 then pure (PLift.up h) else
    throw <| IO.userError "the vocabulary has no token but the mask"
  let trainData ← IO.ofExcept (Indices.ofTensor? (← Tensor.randint 1 vocab.toInt64 #[numTokens] (_range := hVocab)) vocab)
  let valData ← IO.ofExcept (Indices.ofTensor? (← Tensor.randint 1 vocab.toInt64 #[numTokens / 10] (_range := hVocab)) vocab)

  runTrainingWithVal modelCfg trainCfg trainData valData

/-- Load text file and convert to ASCII tokens -/
def loadTextFile (path : System.FilePath) : IO (Array Int64) := do
  let contents ← IO.FS.readFile path
  return asciiEncode contents

/-- Parse command line arguments -/
structure Args where
  generateOnly : Bool := false
  checkpointDir : System.FilePath := "checkpoints/diffusion"
  prompt : String := ""
  numBlocks : Nat := 4
  temperature : Float := 0.9
  deriving Repr

private def parseFloat? (s : String) : Option Float :=
  match s.splitOn "." with
  | [whole] => whole.toNat?.map (·.toFloat)
  | [whole, frac] =>
    match whole.toNat?, frac.toNat? with
    | some w, some f => some (w.toFloat + f.toFloat / (10.0 ^ frac.length.toFloat))
    | _, _ => none
  | _ => none

partial def parseArgs (args : List String) (acc : Args := {}) : Except String Args :=
  match args with
  | [] => pure acc
  | flag :: rest =>
    if flag == "--generate" || flag == "-g" then
      -- An argument after the flag that is not itself a flag is the checkpoint path.
      match rest with
      | path :: rest' =>
        if path.startsWith "-" then parseArgs rest { acc with generateOnly := true }
        else parseArgs rest' { acc with generateOnly := true, checkpointDir := path }
      | [] => pure { acc with generateOnly := true }
    else
      match rest with
      | [] => throw s!"{flag}: missing value or unknown option"
      | value :: rest' =>
        if flag == "--checkpoint" || flag == "-c" then parseArgs rest' { acc with checkpointDir := value }
        else if flag == "--prompt" || flag == "-p" then parseArgs rest' { acc with prompt := value }
        else if flag == "--blocks" || flag == "-n" then
          match value.toNat? with
          | some n => parseArgs rest' { acc with numBlocks := n }
          | none => throw s!"{flag}: '{value}' is not a number"
        else if flag == "--temperature" || flag == "-t" then
          match parseFloat? value with
          | some t => parseArgs rest' { acc with temperature := t }
          | none => throw s!"{flag}: '{value}' is not a number"
        else throw s!"unknown option {flag}"

def printUsage : IO Unit := do
  IO.println "Usage: TrainDiffusion [options]"
  IO.println ""
  IO.println "Options:"
  IO.println "  --generate, -g [path]   Load checkpoint and generate (skip training)"
  IO.println "  --checkpoint, -c <path> Checkpoint directory (default: checkpoints/diffusion)"
  IO.println "  --prompt, -p <text>     Prompt for generation (default: empty)"
  IO.println "  --blocks, -n <num>      Number of blocks to generate (default: 4)"
  IO.println "  --temperature, -t <val> Sampling temperature (default: 0.9)"
  IO.println ""
  IO.println "Examples:"
  IO.println "  TrainDiffusion                           # Train from scratch"
  IO.println "  TrainDiffusion --generate                # Generate from default checkpoint"
  IO.println "  TrainDiffusion -g checkpoints/best -n 8  # Generate 8 blocks from checkpoint"
  IO.println "  TrainDiffusion -g -p \"ROMEO:\" -t 0.7     # Generate with prompt"

def runGeneration (modelCfg : Config) (params : DiffusionParams modelCfg)
    (prompt : String) (numBlocks : Nat) (temperature : Float) : IO Unit := do
  -- Initialize rotary cache for generation
  let rotaryCache ← RotaryCache.init modelCfg.seq_len modelCfg.half_head_dim

  -- Generate multiple blocks with continuity
  IO.println ""
  IO.println s!"=== Generating {numBlocks} Continuous Blocks (Animated) ==="
  if prompt != "" then
    IO.println s!"Starting prompt: \"{prompt}\""

  let ⟨hk⟩ ← if h : 4 ≤ modelCfg.seq_len.val then pure (PLift.up h) else
    throw <| IO.userError s!"Generation decodes 4 positions per step; seq_len={modelCfg.seq_len} is shorter"
  let blocks ← sampleAnimatedMultiple params rotaryCache
      (numBlocks := numBlocks) (k := 4) (hk := hk) (temperature := temperature) (frameDelay := 60)
      (prompt := prompt) (displayWidth := 80) (overlap := 32)

  -- Show continuous joined text
  IO.println ""
  IO.println "=== Complete Continuous Text ==="
  IO.println "---"
  IO.println (String.join blocks.toList)
  IO.println "---"
  IO.println ""
  IO.println "Done!"

def main (args : List String) : IO Unit := do
  -- Check for help
  if args.contains "--help" || args.contains "-h" then
    printUsage
    return

  let parsedArgs ← IO.ofExcept (parseArgs args)

  IO.println "Starting..."
  IO.println "=== Tyr Discrete Diffusion ==="
  IO.println ""
  (← IO.getStdout).flush

  -- Small model config (matches nanoGPT style)
  let modelCfg : Config := Config.small
  IO.println s!"Model config: vocab={modelCfg.vocab_size}, seq_len={modelCfg.seq_len}"
  IO.println s!"  n_layer={modelCfg.n_layer}, n_head={modelCfg.n_head}, n_embd={modelCfg.n_embd}"
  IO.println s!"  diffusion_steps={modelCfg.diffusion_steps}, context_len={modelCfg.context_len}"

  -- Check if we're in generate-only mode
  if parsedArgs.generateOnly then
    IO.println ""
    IO.println s!"Loading checkpoint from: {parsedArgs.checkpointDir}"

    -- Check if checkpoint exists
    let ckptExists ← Tyr.Checkpoint.checkpointExists parsedArgs.checkpointDir
    if !ckptExists then
      IO.println s!"Error: Checkpoint not found at {parsedArgs.checkpointDir}"
      IO.println "Train a model first or specify a valid checkpoint path."
      return

    let params ← loadDiffusionParams modelCfg parsedArgs.checkpointDir
    runGeneration modelCfg params parsedArgs.prompt parsedArgs.numBlocks parsedArgs.temperature
    return

  -- Training mode
  let trainCfg : TrainConfig := {
    maxIters := 5000
    evalInterval := 500
    logInterval := 100
    learningRate := 1e-2
    minLr := 1e-4
    warmupIters := 200
    lrDecayIters := 5000
    gradClip := 1.0
    batchSize := 64
    weightDecay := 0.0
  }

  -- Try to load Shakespeare data
  IO.println ""
  IO.println "Loading data..."
  (← IO.getStdout).flush

  let shakespeareExists ← do
    try
      let _ ← IO.FS.readFile "data/shakespeare_char/input.txt"
      pure true
    catch _ =>
      pure false

  let trainedParams ← if shakespeareExists then
    IO.println "Found Shakespeare text file..."
    let tokens ← loadTextFile "data/shakespeare_char/input.txt"
    IO.println s!"Loaded {tokens.size} tokens"

    -- Split 90/10 for train/val
    let splitIdx := tokens.size * 9 / 10
    let trainTokens := (tokens.extract 0 splitIdx).map (·.toInt.toNat)
    let valTokens := (tokens.extract splitIdx tokens.size).map (·.toInt.toNat)

    let nTrain : Nat := trainTokens.size
    let nVal : Nat := valTokens.size

    IO.println s!"Training set: {nTrain} tokens"
    IO.println s!"Validation set: {nVal} tokens"

    -- Convert to tensors
    let trainData ← IO.ofExcept (Indices.ofArray? trainTokens modelCfg.vocab_size)
    let valData ← IO.ofExcept (Indices.ofArray? valTokens modelCfg.vocab_size)

    runTrainingWithVal modelCfg trainCfg trainData valData
  else
    IO.println "Shakespeare data not found, using random tokens for testing..."
    runTrainingRandom modelCfg trainCfg

  -- Generate after training
  runGeneration modelCfg trainedParams parsedArgs.prompt parsedArgs.numBlocks parsedArgs.temperature

end Examples.TrainDiffusion

def main (args : List String) : IO Unit := Examples.TrainDiffusion.main args
