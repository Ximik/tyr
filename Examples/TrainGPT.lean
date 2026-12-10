/-
  GPT Training Script

  Train a tiny GPT model on Shakespeare character data.
  Uses the same data format as nanoGPT.
-/
import Tyr
import Tyr.Lib.Checkpoint.Snapshot
import Examples.GPT.GPT
import Examples.GPT.Train
import Examples.GPT.GPTDataLoader

namespace Examples.TrainGPT

open Tyr
open Examples.GPT
open Examples.GPT.Train
open Tyr.Checkpoint

-- Shakespeare character vocabulary (65 chars)
-- This must match the prepare.py encoding
def shakespeareChars : String :=
  "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

def charToInt (c : Char) : Int64 :=
  match shakespeareChars.toList.findIdx? (· == c) with
  | some idx => idx.toInt64
  | none => 0  -- fallback to newline

def intToChar (i : Int64) : Char :=
  shakespeareChars.toList.getD i.toUInt64.toNat '\n'

def encode (s : String) : Array Int64 :=
  s.toList.toArray.map charToInt

def decode (tokens : Array Int64) : String :=
  String.ofList (tokens.toList.map intToChar)

/-- Train with data of known size (legacy, no validation) -/
def runTraining {n : Nat} (modelCfg : Config) (trainCfg : TrainConfig)
    (trainData : Tokens (device := .CPU) #[n] modelCfg.vocab_size) : IO (GPTParams (device := trainCfg.device) modelCfg) := do
  IO.println ""
  IO.println "Initializing model..."
  -- Create model directly on target device
  let params ← GPTParams.init modelCfg trainCfg.device
  -- Initialize optimizer state using Optax-style API
  let opt := Optim.adamw (lr := trainCfg.learningRate)
  let optState := opt.init params

  IO.println s!"Model initialized with {modelCfg.n_layer} layers"
  IO.println ""

  -- Train
  let finalParams ← trainLoop trainCfg params optState trainData

  IO.println ""
  return finalParams

/-- Train with validation data and checkpointing -/
def runTrainingWithVal {nTrain nVal : Nat} (modelCfg : Config) (trainCfg : TrainConfig)
    (trainData : Tokens (device := .CPU) #[nTrain] modelCfg.vocab_size) (valData : Tokens (device := .CPU) #[nVal] modelCfg.vocab_size)
    (checkpointDir : Option System.FilePath := none) : IO (GPTParams (device := trainCfg.device) modelCfg) := do
  IO.println ""
  IO.println "Initializing model..."
  -- Create model directly on target device
  let params ← GPTParams.init modelCfg trainCfg.device
  -- Initialize optimizer state using Optax-style API
  let opt := Optim.adamw (lr := trainCfg.learningRate)
  let optState := opt.init params

  IO.println s!"Model initialized with {modelCfg.n_layer} layers"
  IO.println ""

  -- Train with validation
  let (finalParams, bestValLoss) ← trainLoopWithVal trainCfg params optState trainData valData

  -- Save final checkpoint if directory specified
  if let some dir := checkpointDir then
    saveCheckpoint finalParams trainCfg.maxIters bestValLoss 0.0 dir

  IO.println ""
  return finalParams

def main (args : List String) : IO UInt32 := do
  let ["--device", name] := args
    | IO.eprintln "usage: TrainGPT --device <cpu|mps|cuda>"; return 2
  let device ← Device.acquireNamed name
  IO.println "Starting..."
  IO.println "=== Tyr GPT Training ==="
  IO.println ""
  (← IO.getStdout).flush

  let deviceName := match device.kind with
    | DeviceKind.MPS => "MPS (Apple Silicon)"
    | DeviceKind.CUDA n => s!"CUDA:{n}"
    | DeviceKind.CPU => "CPU"
  IO.println s!"Using device: {deviceName}"
  IO.println ""

  -- nanoGPT CPU configuration for Shakespeare character-level training
  -- https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py
  -- CPU command: python train.py config/train_shakespeare_char.py --device=cpu --compile=False
  --              --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12
  --              --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
  let modelCfg := Config.nanogpt_cpu_shakespeare
  IO.println s!"Model config: vocab={modelCfg.vocab_size}, block={modelCfg.block_size}, embd={modelCfg.n_embd}, heads={modelCfg.n_head}, layers={modelCfg.n_layer}, dropout={modelCfg.dropout}"

  let trainCfg : TrainConfig := {
    maxIters := 5000
    evalInterval := 500
    logInterval := 50
    learningRate := 1e-3
    minLr := 1e-4
    warmupIters := 100
    lrDecayIters := 2000
    gradClip := 1.0      -- Enable gradient clipping
    batchSize := 12
    blockSize := modelCfg.block_size
    device := device     -- Use selected device (MPS/CUDA/CPU)
  }

  -- Try to load Shakespeare data, fall back to random data
  IO.println ""
  IO.println "Loading data..."
  (← IO.getStdout).flush

  -- Check if training data exists
  let trainFileExists ← do
    try
      let _ ← Data.binFileTokenCount "data/shakespeare_char/train.bin"
      pure true
    catch _ =>
      pure false

  -- Check if validation data exists
  let valFileExists ← do
    try
      let _ ← Data.binFileTokenCount "data/shakespeare_char/val.bin"
      pure true
    catch _ =>
      pure false

  let trainedParams ← if trainFileExists then
    IO.println "Found Shakespeare data..."

    -- Load training data
    let nTrain ← Data.binFileTokenCount "data/shakespeare_char/train.bin"
    IO.println s!"Training set: {nTrain} tokens"
    let trainData ← IO.ofExcept (Indices.ofTensor? (← Tensor.loadU16Bin nTrain "data/shakespeare_char/train.bin") modelCfg.vocab_size)

    -- Use validation if available
    if valFileExists then
      let nVal ← Data.binFileTokenCount "data/shakespeare_char/val.bin"
      IO.println s!"Validation set: {nVal} tokens"
      let valData ← IO.ofExcept (Indices.ofTensor? (← Tensor.loadU16Bin nVal "data/shakespeare_char/val.bin") modelCfg.vocab_size)
      IO.println "Training with validation..."
      runTrainingWithVal modelCfg trainCfg trainData valData (some "checkpoints/gpt")
    else
      IO.println "No validation data found, training without validation..."
      runTraining modelCfg trainCfg trainData
  else
    IO.println "Shakespeare data not found, using random tokens for testing..."
    let numTokens : Nat := 10000
    let ⟨hVocab⟩ ← if h : 0 < modelCfg.vocab_size then pure (PLift.up h) else
      throw <| IO.userError "vocab_size must be positive"
    let tokens ← Indices.randint modelCfg.vocab_size #[numTokens] (_pos := hVocab)
    runTraining modelCfg trainCfg tokens

  -- Generate some text
  IO.println ""
  IO.println "=== Generating Shakespeare ==="
  IO.println ""

  let prompt := "ROMEO:"
  let promptTokens := encode prompt
  IO.println s!"Prompt: \"{prompt}\""

  let generated ← generate trainedParams promptTokens 200 1.0
  let text := decode generated

  IO.println "Generated text:"
  IO.println "---"
  IO.println text
  IO.println "---"
  IO.println ""
  IO.println "Done!"
  return 0

end Examples.TrainGPT

def main (args : List String) : IO UInt32 := Examples.TrainGPT.main args
