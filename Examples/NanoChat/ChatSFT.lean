/-
  Examples/NanoChat/ChatSFT.lean

  nanochat's `scripts/chat_sft.py`: fine-tune a base checkpoint on a mixture
  of SmolTalk, MMLU and GSM8K conversations packed into BOS-aligned rows by
  best fit with padding, the loss over the assistant's tokens only, and save
  the result to `<base>/chatsft_checkpoints/<tag>/`.
-/
import Examples.NanoChat.Bpb
import Examples.NanoChat.ChatEval
import Examples.NanoChat.Checkpoint
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Examples.NanoChat.Tasks
import Examples.NanoChat.Tokenizer
import Tyr.Lib.Train.Pipeline
import Tyr.Lib.Text.Decimal

namespace Examples.NanoChat.ChatSFT

open Lean Tyr Tyr.Tokenizer Tyr.Data.Task Tyr.Data.TaskClass Examples.NanoChat Examples.NanoChat.GPT

/-! ## Data -/

/-- `chat_sft`'s data generator between batches: the next row to fetch, the
conversations taken so far (both strided by the world size from the rank),
the epoch, the batches made and the conversation buffer. -/
structure Loader where
  cursor : Nat
  consumed : Nat
  epoch : Nat := 1
  batches : Nat := 0
  buffer : Array Rendered := #[]

def Loader.start (rank : Nat) : Loader := { cursor := rank, consumed := rank }

/-- One batch of `rows` rows of `seq` tokens: inputs, targets and which targets
are trained (assistant tokens, not padding). -/
def Loader.next {device : Device} (l : Loader) (data : Dataset Tasks.Example) (hData : 0 < data.size)
    (chat : ChatTokens) (encode : String → Array UInt32) (vocab : Nat) (world : PosNat) (rows seq : Nat) :
    IO (Bpb.Batch rows seq vocab device × Loader) := do
  let state ← IO.mkRef l
  let fetch : IO Rendered := do
    let s ← state.get
    let e := data.get ⟨s.cursor % data.size, Nat.mod_lt _ hData⟩
    let cursor := s.cursor + world.val
    let (cursor, epoch) := if cursor ≥ data.size then (cursor % data.size, s.epoch + 1) else (cursor, s.epoch)
    state.set { s with cursor, epoch }
    pure (render chat encode e.conversation)
  let mut inputs : Array Nat := #[]
  let mut targets : Array Nat := #[]
  let mut valid : Array Float := #[]
  for _ in [:rows] do
    let (row, buffer, taken) ← packRow (seq + 1) 100 chat.bos fetch (← state.get).buffer
    state.modify fun s => { s with buffer, consumed := s.consumed + taken * world.val }
    inputs := inputs ++ (row.ids.extract 0 seq).map (·.toNat)
    targets := targets ++ (row.ids.extract 1 (seq + 1)).map (·.toNat)
    valid := valid ++ (Array.range seq).map fun j =>
      if row.mask[j + 1]! && (row.content == seq + 1 || j + 1 < row.content) then 1.0 else 0.0
  let toIndices (ids : Array Nat) : IO (Indices #[rows, seq] vocab device) := do
    let flat ← IO.ofExcept (Indices.ofArray? ids vocab)
    if h : ids.size = rows * seq then pure ((flat.reshape #[rows, seq] (by simp [h])).to device)
    else throw <| IO.userError s!"{ids.size} tokens for {rows} rows of {seq}"
  let v ← IO.ofExcept (Tensor.fromFloatArrayAs? valid #[rows, seq])
  let batch : Bpb.Batch rows seq vocab device := {
    inputs := ← toIndices inputs, targets := ← toIndices targets
    valid := some (Tensor.logicalNot (Tensor.ltScalar (v.to device) 0.5)) }
  pure (batch, { (← state.get) with batches := (← state.get).batches + 1 })

/-- `get_lr_multiplier` of the progress through the data. -/
def lrMultiplier (warmupRatio warmdownRatio finalLrFrac progress : Float) : Float :=
  if progress < warmupRatio then (progress + 1e-8) / warmupRatio
  else if progress ≤ 1.0 - warmdownRatio then 1.0
  else
    let decay := (progress - (1.0 - warmdownRatio)) / warmdownRatio
    (1.0 - decay) * 1.0 + decay * finalLrFrac

/-- `get_muon_momentum`: 0.85 to 0.95 over 300 steps. -/
def muonMomentum (step : Nat) : Float :=
  let frac := min (step.toFloat / 300.0) 1.0
  (1.0 - frac) * 0.85 + frac * 0.95

/-! ## Options -/

def options : List String := [
  "run", "device-type", "dtype", "model-tag", "model-step", "load-optimizer", "num-iterations", "max-seq-len",
  "device-batch-size", "total-batch-size", "embedding-lr", "unembedding-lr", "matrix-lr", "init-lr-frac",
  "warmup-ratio", "warmdown-ratio", "final-lr-frac", "eval-every", "eval-tokens", "chatcore-every",
  "chatcore-max-cat", "chatcore-max-sample", "mmlu-epochs", "gsm8k-epochs"]

structure Options where
  device : Option DeviceKind
  dtype : DType
  modelTag : Option String
  modelStep : Option Nat
  loadOptimizer : Bool
  numIterations : Option PosNat
  maxSeqLen : Option Nat
  deviceBatchSize : Option Nat
  totalBatchSize : Option Nat
  embeddingLr : Option Float
  unembeddingLr : Option Float
  matrixLr : Option Float
  initLrFrac : Float
  warmupRatio : Float
  warmdownRatio : Float
  finalLrFrac : Float
  evalEvery : Option PosNat
  evalTokens : Nat
  chatcoreEvery : Option PosNat
  chatcoreMaxCat : Option Nat
  chatcoreMaxSample : Option Nat
  mmluEpochs : Nat
  gsm8kEpochs : Nat
  user : Json

private def positive (n : Int) : Option PosNat :=
  if h : 0 < n.toNat then some ⟨n.toNat, h⟩ else none

def Options.parse (argv : List String) : Except String Options := do
  let a ← Cli.parse argv options
  let device ← a.deviceType
  let dtype ← match a.string "dtype" "float32" with
    | "float32" => pure DType.Float32
    | "bfloat16" => pure DType.BFloat16
    | d => throw s!"--dtype: '{d}' is neither float32 nor bfloat16"
  let optNat (name : String) : Except String (Option Nat) := do
    let v ← a.int name (-1)
    pure (if v ≥ 0 then some v.toNat else none)
  let optFloat (name : String) : Except String (Option Float) := do
    let v ← a.float name (-1.0)
    pure (if v ≥ 0 then some v else none)
  let tag := a.string "model-tag" ""
  let int (name : String) (d : Int) : Except String (String × Json) := do
    pure (name.replace "-" "_", toJson (← a.int name d))
  let float (name : String) (d : Float) : Except String (String × Json) := do
    pure (name.replace "-" "_", ← Text.Decimal.floatJson (← a.float name d))
  let given (name : String) (j : Except String (String × Json)) : Except String (String × Json) := do
    if (← a.int name (-1)) < 0 && (← a.float name (-1.0)) < 0 then pure (name.replace "-" "_", Json.null) else j
  pure {
    device, dtype, modelTag := if tag.isEmpty then none else some tag
    modelStep := ← optNat "model-step", loadOptimizer := (← a.int "load-optimizer" 1) != 0
    numIterations := positive (← a.int "num-iterations" (-1))
    maxSeqLen := ← optNat "max-seq-len", deviceBatchSize := ← optNat "device-batch-size"
    totalBatchSize := ← optNat "total-batch-size"
    embeddingLr := ← optFloat "embedding-lr", unembeddingLr := ← optFloat "unembedding-lr"
    matrixLr := ← optFloat "matrix-lr"
    initLrFrac := ← a.float "init-lr-frac" 0.8, warmupRatio := ← a.float "warmup-ratio" 0.0
    warmdownRatio := ← a.float "warmdown-ratio" 0.5, finalLrFrac := ← a.float "final-lr-frac" 0.0
    evalEvery := positive (← a.int "eval-every" 200), evalTokens := ← a.nat "eval-tokens" (40 * 524288)
    chatcoreEvery := positive (← a.int "chatcore-every" 200)
    chatcoreMaxCat := ← optNat "chatcore-max-cat", chatcoreMaxSample := ← optNat "chatcore-max-sample"
    mmluEpochs := ← a.nat "mmlu-epochs" 3, gsm8kEpochs := ← a.nat "gsm8k-epochs" 4
    user := Json.mkObj [
      ("run", toJson (a.string "run" "dummy")), ("device_type", toJson (a.string "device-type" "")),
      ("model_tag", if tag.isEmpty then Json.null else toJson tag),
      ← given "model-step" (int "model-step" (-1)), ← int "load-optimizer" 1, ← int "num-iterations" (-1),
      ← given "max-seq-len" (int "max-seq-len" (-1)), ← given "device-batch-size" (int "device-batch-size" (-1)),
      ← given "total-batch-size" (int "total-batch-size" (-1)),
      ← given "embedding-lr" (float "embedding-lr" (-1.0)), ← given "unembedding-lr" (float "unembedding-lr" (-1.0)),
      ← given "matrix-lr" (float "matrix-lr" (-1.0)), ← float "init-lr-frac" 0.8, ← float "warmup-ratio" 0.0,
      ← float "warmdown-ratio" 0.5, ← float "final-lr-frac" 0.0, ← int "eval-every" 200,
      ← int "eval-tokens" (40 * 524288), ← int "chatcore-every" 200, ← int "chatcore-max-cat" (-1),
      ← int "chatcore-max-sample" 24, ← int "mmlu-epochs" 3, ← int "gsm8k-epochs" 4] }

/-! ## Training -/

/-- What the loop logs: the debiased smoothed training loss after a step, and
the validation bits per byte at a step. -/
inductive Event where
  | trainLoss (step : Nat) (loss : Float)
  | valBpb (step : Nat) (bpb : Float)
  /-- Each task's accuracy. -/
  | chatCore (step : Nat) (accuracies : List (String × Float))

private def ema (smooth loss : Float) : Float := 0.9 * smooth + (1.0 - 0.9) * loss

/-- The training and validation mixtures. -/
def mixtures (base : System.FilePath) (o : Options) : IO (Dataset Tasks.Example × Dataset Tasks.Example) := do
  let mmlu ← Tasks.mmlu base "auxiliary_train"
  let gsm8k ← Tasks.gsm8k base "main" "train"
  let train := mixture (#[← Tasks.smolTalk base "train"] ++ Array.replicate o.mmluEpochs mmlu
    ++ Array.replicate o.gsm8kEpochs gsm8k) 42
  let first (d : Dataset Tasks.Example) (n : Nat) : IO (Dataset Tasks.Example) :=
    if h : n ≤ d.size then pure (d.slice 0 n ⟨1, by decide⟩ h)
    else throw <| IO.userError s!"a validation task has {d.size} rows, fewer than {n}"
  let val := mixture #[← Tasks.smolTalk base "test", ← first (← Tasks.mmlu base "test") 5200,
    ← first (← Tasks.gsm8k base "main" "test") 420] 42
  pure (train, val)

/-- `data` gives the training and validation datasets from the base directory. -/
def train (o : Options) (data : System.FilePath → IO (Dataset Tasks.Example × Dataset Tasks.Example) := (mixtures · o))
    (report : Event → IO Unit := fun _ => pure ()) : IO Unit :=
    Train.Pipeline.withTorchrun fun launch => do
  let world : PosNat ← if h : 0 < launch.worldSize then pure ⟨launch.worldSize, h⟩ else
    throw <| IO.userError "WORLD_SIZE must be positive"
  let kind ← match o.device with
    | some d => pure d
    | none => Cli.autodetect
  let device ← Train.Pipeline.acquireTrainingDevice kind launch.localRank (launch.worldSize > 1)
  let print0 (s : String) : IO Unit := if launch.rank == 0 then IO.println s else pure ()
  Tyr.manualSeed 42
  let base ← Data.baseDir
  let (dir, modelStep) ← Checkpoint.locate base .base o.modelTag o.modelStep
  let ckpt ← Checkpoint.loadMeta dir modelStep
  let tok ← Tokenizer.load (base / "tokenizer" / "tokenizer.tiktoken")
  let (trainData, valData) ← data base
  match o.dtype with
  | .Float32 =>
    run (dtype := .Float32) o ckpt dir modelStep launch.rank world device base tok trainData valData print0 report
      (some ⟨inferInstance⟩)
  | .BFloat16 =>
    if device == .CPU then
      run (dtype := .BFloat16) o ckpt dir modelStep launch.rank world .CPU base tok trainData valData print0 report
        (some ⟨inferInstance⟩)
    else if o.chatcoreEvery.isSome then
      throw <| IO.userError "ChatCORE generates with a KV cache, which allocates bfloat16 on the CPU only"
    else run (dtype := .BFloat16) o ckpt dir modelStep launch.rank world device base tok trainData valData print0 report none
  | d => throw <| IO.userError s!"unsupported compute dtype {d}"
where
  run {dtype : DType} [Compute dtype] (o : Options) (ckpt : Checkpoint.Meta) (dir : System.FilePath)
      (modelStep rank : Nat) (world : PosNat) (device : Device) (base : System.FilePath) (tok : BPETokenizer)
      (trainData valData : Dataset Tasks.Example) (print0 : String → IO Unit) (report : Event → IO Unit)
      (constants : Option (PLift (DType.ConstantSupported dtype device))) : IO Unit := do
    let cfg := ckpt.modelConfig
    let inherit {α : Type} (name : String) (given : Option α) (pretrained : Option α) (fallback : α) [ToString α] :
        IO α := do
      let v := given.getD (pretrained.getD fallback)
      if given.isNone then print0 s!"Inherited {name}={v} from pretrained checkpoint"
      pure v
    let fromUser (key : String) : Option Float := (ckpt.userConfig.getObjValAs? Float key).toOption
    let T ← inherit "max_seq_len" o.maxSeqLen (ckpt.train.map (·.maxSeqLen)) 2048
    let B ← inherit "device_batch_size" o.deviceBatchSize (ckpt.train.map (·.deviceBatchSize)) 32
    let ⟨hB⟩ ← if h : 0 < B then pure (PLift.up h) else throw <| IO.userError "device_batch_size must be positive"
    let total ← inherit "total_batch_size" o.totalBatchSize (ckpt.train.map (·.totalBatchSize)) 524288
    let embeddingLr ← inherit "embedding_lr" o.embeddingLr (fromUser "embedding_lr") 0.3
    let unembeddingLr ← inherit "unembedding_lr" o.unembeddingLr (fromUser "unembedding_lr") 0.004
    let matrixLr ← inherit "matrix_lr" o.matrixLr (fromUser "matrix_lr") 0.02
    let ⟨hT⟩ ← if h : T ≤ cfg.rotaryLen then pure (PLift.up h) else
      throw <| IO.userError "max-seq-len exceeds the rotary tables"
    let ⟨hTrain⟩ ← if h : 0 < trainData.size then pure (PLift.up h) else throw <| IO.userError "no training rows"
    let ⟨hVal⟩ ← if h : 0 < valData.size then pure (PLift.up h) else throw <| IO.userError "no validation rows"
    let worldTokens := B * T * world.val
    if worldTokens == 0 || total % worldTokens != 0 then
      throw <| IO.userError s!"total_batch_size ({total}) must be a multiple of {worldTokens}"
    let gradAccum := total / worldTokens
    print0 s!"Total batch size {total} => gradient accumulation steps: {gradAccum}"
    let chat ← IO.ofExcept (Tokenizer.chatTokens tok)
    let encode := Tyr.Tokenizer.encode tok
    let tokenBytes ← TokenBytes.load (base / "tokenizer" / "token_bytes.safetensors") cfg.vocabSize device
    let rope ← cfg.rope device
    let sh ← IO.ofExcept (Optim.Sharding.make? cfg world rank)
    let mut model ← Checkpoint.loadModel dir modelStep cfg dtype device
    let setup : Optim.Setup := { unembeddingLr, embeddingLr, matrixLr, initialLrFrac := o.initLrFrac }
    let mut state := Optim.State.init sh model
    let mut applied : Optim.Schedule := { muonWeightDecay := 0.0 }
    if o.loadOptimizer then
      if ← (Checkpoint.optimDir dir modelStep rank).pathExists then
        let (s, sched) ← Checkpoint.loadOptim dir modelStep state ckpt.step
        state := s
        applied := { sched with lrMultiplier := 1.0 }
        print0 "Loaded optimizer state from pretrained checkpoint (momentum buffers only, LRs reset)"
      else print0 "WARNING: optimizer checkpoint not found, starting with fresh optimizer (slightly worse)"
    let numIterations := o.numIterations.map (·.val)
    let mut loader := Loader.start rank
    let (x0, l0) ← loader.next (device := device) trainData hTrain chat encode cfg.vocabSize world B T
    let mut batch := x0
    loader := l0
    let progressOf (l : Loader) : Float := match numIterations with
      | some n => l.batches.toFloat / n.toFloat
      | none => l.consumed.toFloat / trainData.size.toFloat
    let lastOf (l : Loader) : Bool := numIterations.any (· ≤ l.batches) || l.consumed ≥ trainData.size
    let mut lastStep := lastOf loader
    let mut progress := 0.0
    let mut step := 0
    let mut valBpb : Option Float := none
    let mut smoothLoss := 0.0
    repeat
      if world.val > 1 then
        let t ← Distributed.allReduce (Tensor.full #[1] (if lastStep then 1.0 else 0.0) false device) .max
        lastStep := (← t.toFloatArray)[0]! > 0.5
      if lastStep || o.evalEvery.any (step % ·.val == 0) then
        let evalSteps := o.evalTokens / worldTokens
        let valRef ← IO.mkRef (Loader.start rank)
        let next : IO (Bpb.Batch B T cfg.vocabSize device) := do
          let (b, l) ← (← valRef.get).next valData hVal chat encode cfg.vocabSize world B T
          valRef.set l
          pure b
        let bpb ← Bpb.evaluate model rope hT tokenBytes next evalSteps
        print0 s!"Step {step} | Validation bpb: {bpb}"
        report (.valBpb step bpb)
        valBpb := some bpb
      if let some every := o.chatcoreEvery then
        if lastStep || (step > 0 && step % every.val == 0) then
          let some ⟨_⟩ := constants | throw <| IO.userError "ChatCORE needs constants of the compute dtype"
          let mut accuracies : List (String × Float) := []
          for (name, _) in ChatEval.tasks do
            let data ← ChatEval.load base name
            let categorical := name != "GSM8K" && name != "HumanEval"
            let outcomes ← ChatEval.evaluate model rope tok data
              { batchSize := ⟨B, hB⟩
                maxProblems := if categorical then o.chatcoreMaxCat else o.chatcoreMaxSample } rank world.val
            let acc ← ChatEval.accuracy outcomes device
            print0 s!"  {name}: {100.0 * acc}%"
            accuracies := accuracies ++ [(name, acc)]
          let core := ChatEval.chatCore accuracies
          let coreCat := ChatEval.chatCore (accuracies.filter fun (n, _) => n != "GSM8K" && n != "HumanEval")
          print0 s!"Step {step} | ChatCORE: {core} | ChatCORE_cat: {coreCat}"
          report (.chatCore step accuracies)
      if lastStep then
        let tag := o.modelTag.getD s!"d{cfg.nLayer}"
        let saved : GPT.Config := { cfg with sequenceLen := T }
        Checkpoint.save (base / "chatsft_checkpoints" / tag) model state applied
          { step, valBpb, modelConfig := saved, userConfig := o.user }
        break
      let mut trainLoss := 0.0
      for _ in [:gradAccum] do
        let logits ← model.forward rope batch.inputs hT
        let some valid := batch.valid | throw <| IO.userError "an SFT batch has a training mask"
        let loss := GPT.maskedLoss logits batch.targets valid
        trainLoss := Tensor.item loss
        Tensor.backwardLoss (Tensor.divScalar loss gradAccum.toFloat)
        let (nb, nl) ← loader.next trainData hTrain chat encode cfg.vocabSize world B T
        batch := nb
        loader := nl
        lastStep := lastStep || lastOf loader
        progress := max progress (progressOf loader)
      let sched : Optim.Schedule := {
        lrMultiplier := lrMultiplier o.warmupRatio o.warmdownRatio o.finalLrFrac progress
        muonMomentum := muonMomentum step, muonWeightDecay := applied.muonWeightDecay }
      let grads ← TensorStruct.grads model
      (model, state) ← Optim.step setup sched model grads state
      applied := sched
      step := step + 1
      smoothLoss := ema smoothLoss trainLoss
      let debiased := smoothLoss / (1.0 - Float.pow 0.9 (step + 1).toFloat)
      report (.trainLoss step debiased)
      print0 s!"step {step} | loss: {debiased} | lrm: {sched.lrMultiplier} | epoch: {loader.epoch}"

end Examples.NanoChat.ChatSFT
