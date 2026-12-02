/-
  Examples/NanoChat/ChatRL.lean

  nanochat's `scripts/chat_rl.py`: on-policy RL on GSM8K from an SFT
  checkpoint. Each training example's completions are sampled by the Engine
  and rewarded by GSM8K's grader; every sampled token of a completion is
  weighted by its reward minus the example's mean reward; pass@k on the test
  split is evaluated every `eval-every` steps. The model is saved to
  `<base>/chatrl_checkpoints/<tag>/` without optimizer state; unlike
  upstream, its metadata holds the step.
-/
import Examples.NanoChat.ChatEval
import Examples.NanoChat.Checkpoint
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Tyr.Lib.Train.GRPO
import Tyr.Lib.Train.Pipeline
import Tyr.Lib.Text.Decimal

namespace Examples.NanoChat.ChatRL

open Lean Tyr Tyr.Tokenizer Tyr.Data.Task Tyr.Data.TaskClass Examples.NanoChat Examples.NanoChat.GPT

def options : List String := [
  "run", "device-type", "dtype", "model-tag", "model-step", "num-epochs", "device-batch-size", "examples-per-step",
  "num-samples", "max-new-tokens", "temperature", "top-k", "embedding-lr", "unembedding-lr", "matrix-lr",
  "weight-decay", "init-lr-frac", "eval-every", "eval-examples", "save-every"]

structure Options where
  device : Option DeviceKind
  dtype : DType
  modelTag : Option String
  modelStep : Option Nat
  numEpochs : Nat
  deviceBatchSize : PosNat
  examplesPerStep : Nat
  numSamples : Nat
  maxNewTokens : Nat
  temperature : Float
  topK : TopK
  setup : Optim.Setup
  weightDecay : Float
  evalEvery : PosNat
  evalExamples : Nat
  saveEvery : PosNat
  user : Json

def Options.parse (argv : List String) : Except String Options := do
  let a ← Cli.parse argv options
  let dtype ← match a.string "dtype" "float32" with
    | "float32" => pure DType.Float32
    | "bfloat16" => pure DType.BFloat16
    | d => throw s!"--dtype: '{d}' is neither float32 nor bfloat16"
  let positive (name : String) (d : Nat) : Except String PosNat := do
    let n ← a.nat name d
    if h : 0 < n then pure ⟨n, h⟩ else throw s!"--{name} must be positive"
  let step ← a.int "model-step" (-1)
  let topK ← a.int "top-k" 50
  let tag := a.string "model-tag" ""
  let int (name : String) (d : Int) : Except String (String × Json) := do
    pure (name.replace "-" "_", toJson (← a.int name d))
  let float (name : String) (d : Float) : Except String (String × Json) := do
    pure (name.replace "-" "_", ← Text.Decimal.floatJson (← a.float name d))
  pure {
    device := ← a.deviceType, dtype, modelTag := if tag.isEmpty then none else some tag
    modelStep := if step ≥ 0 then some step.toNat else none
    numEpochs := ← a.nat "num-epochs" 1, deviceBatchSize := ← positive "device-batch-size" 8
    examplesPerStep := ← a.nat "examples-per-step" 16, numSamples := ← a.nat "num-samples" 16
    maxNewTokens := ← a.nat "max-new-tokens" 256, temperature := ← a.float "temperature" 1.0
    topK := if h : 0 < topK.toNat then some ⟨topK.toNat, h⟩ else none
    setup := { embeddingLr := ← a.float "embedding-lr" 0.2, unembeddingLr := ← a.float "unembedding-lr" 0.004
               matrixLr := ← a.float "matrix-lr" 0.02, initialLrFrac := ← a.float "init-lr-frac" 0.05 }
    weightDecay := ← a.float "weight-decay" 0.0
    evalEvery := ← positive "eval-every" 60, evalExamples := ← a.nat "eval-examples" 400
    saveEvery := ← positive "save-every" 60
    user := Json.mkObj [
      ("run", toJson (a.string "run" "dummy")), ("device_type", toJson (a.string "device-type" "")),
      ("model_tag", if tag.isEmpty then Json.null else toJson tag), ← int "model-step" (-1),
      ← int "num-epochs" 1, ← int "device-batch-size" 8, ← int "examples-per-step" 16, ← int "num-samples" 16,
      ← int "max-new-tokens" 256, ← float "temperature" 1.0, ← int "top-k" 50, ← float "embedding-lr" 0.2,
      ← float "unembedding-lr" 0.004, ← float "matrix-lr" 0.02, ← float "weight-decay" 0.0,
      ← float "init-lr-frac" 0.05, ← int "eval-every" 60, ← int "eval-examples" 400, ← int "save-every" 60] }

/-- Completions of a prompt: the token sequences, prompt included, and for
each token whether it was sampled. -/
abbrev Sampler := Array UInt32 → (numSamples : PosNat) → (maxTokens : Nat) → (temperature : Float) → TopK →
  IO (Array (Array UInt32) × Array (Array Bool))

/-- What the loop logs. -/
inductive Event where
  /-- pass@k for k from 1 to the device batch size. -/
  | passAtK (step : Nat) (rates : Array Float)
  | passLoss (step example_ pass : Nat) (loss : Float)
  | reward (step : Nat) (meanReward meanLength : Float)

/-- One example's rollouts as padded rows: inputs, targets, which targets were
sampled, the rewards and the sequences' lengths. -/
structure Rollouts (rows width vocab : Nat) (device : Device) where
  inputs : Indices #[rows, width] vocab device
  targets : Indices #[rows, width] vocab device
  sampled : Tensor ⟨#[rows, width], .Bool, device⟩
  rewards : Tensor ⟨#[rows], .Float32, device⟩
  lengths : Array Nat

/-- `get_batch`'s rows of one example: sequences padded with
`<|assistant_end|>`, inputs and targets shifted by one. -/
def rollouts {device : Device} (sequences : Array (Array UInt32)) (masks : Array (Array Bool)) (rewards : Array Float)
    (pad : UInt32) (vocab : Nat) :
    IO ((width : Nat) × Rollouts sequences.size width vocab device) := do
  let longest := sequences.foldl (fun w s => max w s.size) 0
  let width := longest - 1
  let padded := sequences.map fun s => s ++ Array.replicate (longest - s.size) pad
  let maskRows := masks.map fun m => m ++ Array.replicate (longest - m.size) false
  let n := sequences.size
  let toIndices (ids : Array Nat) : IO (Indices #[n, width] vocab device) := do
    let flat ← IO.ofExcept (Indices.ofArray? ids vocab)
    if h : ids.size = n * width then pure ((flat.reshape #[n, width] (by simp [h])).to device)
    else throw <| IO.userError "ragged rollouts"
  let sampled ← IO.ofExcept (Tensor.fromFloatArrayAs?
    (maskRows.flatMap fun m => (m.extract 1 longest).map fun b => if b then 1.0 else 0.0) #[n, width])
  let r ← IO.ofExcept (Tensor.fromFloatArrayAs? rewards #[n])
  pure ⟨width, {
    inputs := ← toIndices (padded.flatMap fun s => (s.extract 0 width).map (·.toNat))
    targets := ← toIndices (padded.flatMap fun s => (s.extract 1 longest).map (·.toNat))
    sampled := Tensor.logicalNot (Tensor.ltScalar (sampled.to device) 0.5)
    rewards := Tensor.toFloat32 (r.to device)
    lengths := sequences.map (·.size) }⟩

/-- `data` gives the GSM8K training and test sets from the base directory; a
`sampler` replaces the Engine's sampling. -/
def train (o : Options)
    (data : System.FilePath → IO (Dataset Tasks.Example × Dataset Tasks.Example) :=
      fun base => do pure (← Tasks.gsm8k base "main" "train", ← Tasks.gsm8k base "main" "test"))
    (sampler : Option Sampler := none) (report : Event → IO Unit := fun _ => pure ()) : IO Unit :=
    Train.Pipeline.withTorchrun fun launch => do
  let world : PosNat ← if h : 0 < launch.worldSize then pure ⟨launch.worldSize, h⟩ else
    throw <| IO.userError "WORLD_SIZE must be positive"
  let kind ← match o.device with
    | some d => pure d
    | none => Cli.autodetect
  let device ← Train.Pipeline.acquireTrainingDevice kind launch.localRank (launch.worldSize > 1)
  Tyr.manualSeed 42
  let base ← Data.baseDir
  let (dir, step) ← Checkpoint.locate base .sft o.modelTag o.modelStep
  let cfg := (← Checkpoint.loadMeta dir step).modelConfig
  let tok ← Tokenizer.load (base / "tokenizer" / "tokenizer.tiktoken")
  let (trainData, valData) ← data base
  match o.dtype with
  | .Float32 => run (dtype := .Float32) (device := device) o cfg dir step launch.rank world tok trainData valData
  | .BFloat16 =>
    if device == .CPU then run (dtype := .BFloat16) (device := .CPU) o cfg dir step launch.rank world tok trainData valData
    else throw <| IO.userError "RL samples with a KV cache, which allocates bfloat16 on the CPU only"
  | d => throw <| IO.userError s!"unsupported compute dtype {d}"
where
  run {dtype : DType} {device : Device} [Compute dtype] [DType.ConstantSupported dtype device] (o : Options)
      (cfg : Config) (dir : System.FilePath) (modelStep rank : Nat) (world : PosNat) (tok : BPETokenizer)
      (trainData valData : Dataset Tasks.Example) : IO Unit := do
    let print0 (s : String) : IO Unit := if rank == 0 then IO.println s else pure ()
    let rope ← cfg.rope device
    let chat ← IO.ofExcept (Tokenizer.chatTokens tok)
    let encode := Tyr.Tokenizer.encode tok
    let mut model ← Checkpoint.loadModel dir modelStep cfg dtype device
    let sample (m : GPT (device := device) cfg dtype) : Sampler := match sampler with
      | some s => s
      | none => fun prompt n maxTokens temperature topK =>
        Engine.generateBatch m rope tok prompt n maxTokens temperature topK
    let numSteps := trainData.size / o.examplesPerStep * o.numEpochs
    print0 s!"Calculated number of steps: {numSteps}"
    if o.examplesPerStep % world.val != 0 then
      throw <| IO.userError "Desired examples per step must be divisible by the number of ranks"
    let examplesPerRank := o.examplesPerStep / world.val
    let ⟨hExamples⟩ ← if h : 0 < examplesPerRank then pure (PLift.up h) else
      throw <| IO.userError "every rank needs an example per step"
    let rankIndices := (Array.range trainData.size).filter (· % world.val == rank)
    let ⟨hIndices⟩ ← if h : 0 < rankIndices.size then pure (PLift.up h) else
      throw <| IO.userError "this rank has no training examples"
    let sh ← IO.ofExcept (Optim.Sharding.make? cfg world rank)
    let mut state := Optim.State.init sh model
    let mut cursor := 0
    let B := o.deviceBatchSize
    let prompt (e : Tasks.Example) : IO (Array UInt32) :=
      if h : e.conversation.next = none then pure (renderForCompletion chat encode e.conversation h)
      else throw <| IO.userError "a GSM8K problem ends with a user message"
    for step in [:numSteps] do
      if step % o.evalEvery.val == 0 then
        let n := min o.evalExamples valData.size
        let mut outcomes : Array (Array Bool) := #[]
        for idx in (Array.range n).filter (fun i => rank ≤ i && (i - rank) % world.val == 0) do
          if h : idx < valData.size then
            let e := valData.get ⟨idx, h⟩
            let p ← prompt e
            let (seqs, _) ← sample model p B 256 1.0 (some ⟨50, by decide⟩)
            outcomes := outcomes.push (← seqs.mapM fun s => do
              Tasks.evaluate e (← IO.ofExcept (decode? tok (s.extract p.size s.size))))
        let counts := (Tyr.Train.GRPO.passCounts outcomes B.val).map (·.toFloat)
        let (counts, records) ← if world.val > 1 then do
            let t ← Distributed.allReduce ((Tensor.fromFloatArray (counts.push outcomes.size.toFloat)).to device) .sum
            let v ← (t.to .CPU).toFloatArray
            pure (v.extract 0 B.val, v[B.val]!)
          else pure (counts, outcomes.size.toFloat)
        let rates := counts.map (· / records)
        print0 s!"Step {step} | {", ".intercalate ((Array.range B.val).toList.map fun k => s!"Pass@{k + 1}: {rates[k]!}")}"
        report (.passAtK step rates)
      let mut rewardMeans : Array Float := #[]
      let mut lengths : Array Nat := #[]
      for exampleStep in [:examplesPerRank] do
        let idx := rankIndices[cursor % rankIndices.size]'(Nat.mod_lt _ hIndices)
        cursor := cursor + 1
        let some e := if h : idx < trainData.size then some (trainData.get ⟨idx, h⟩) else none
          | throw <| IO.userError s!"no training example {idx}"
        let p ← prompt e
        let mut seqs : Array (Array UInt32) := #[]
        let mut masks : Array (Array Bool) := #[]
        for _ in [:o.numSamples / B.val] do
          let (s, m) ← sample model p B o.maxNewTokens o.temperature o.topK
          seqs := seqs ++ s
          masks := masks ++ m
        let rewards ← seqs.mapM fun s => do Tasks.reward e (← IO.ofExcept (decode? tok (s.extract p.size s.size)))
        let ⟨width, r⟩ ← rollouts (device := device) seqs masks rewards chat.assistantEnd cfg.vocabSize
        let ⟨hW⟩ ← if h : width ≤ cfg.rotaryLen then pure (PLift.up h) else
          throw <| IO.userError "a rollout exceeds the rotary tables"
        let advantages := Tyr.Train.GRPO.advantages r.rewards
        let passes := seqs.size / B.val
        let ⟨hPasses⟩ ← if h : 0 < passes then pure (PLift.up h) else throw <| IO.userError "no full pass of samples"
        for pass in [:passes] do
          let b0 := pass * B.val
          let ⟨hb⟩ ← if h : b0 + B.val ≤ seqs.size then pure (PLift.up h) else throw <| IO.userError "a partial pass"
          let inputs := r.inputs.slice 0 b0 B.val (by simp) (by simpa using hb)
          let targets := r.targets.slice 0 b0 B.val (by simp) (by simpa using hb)
          let sampled := r.sampled.slice 0 b0 B.val (by simp) (by simpa using hb)
          let adv := advantages.slice 0 b0 B.val (by simp) (by simpa using hb)
          let logits ← model.forward rope inputs hW
          let logProbs := Tensor.mulScalar ((lossPerToken logits targets).reshape #[B.val, width]) (-1.0)
          let loss := Tyr.Train.GRPO.loss logProbs adv sampled ⟨passes, hPasses⟩ ⟨examplesPerRank, hExamples⟩
          Tensor.backwardLoss loss
          let rewardMean := Tensor.item (Tensor.meanAll (r.rewards.slice 0 b0 B.val (by simp) (by simpa using hb)))
          print0 s!"Step {step}/{numSteps} | Example step {exampleStep} | Pass {pass} | loss: {Tensor.item loss} | Average reward: {rewardMean}"
          report (.passLoss step exampleStep pass (Tensor.item loss))
        rewardMeans := rewardMeans.push (Tensor.item (Tensor.meanAll r.rewards))
        lengths := lengths ++ r.lengths
      let mut meanReward := rewardMeans.foldl (· + ·) 0.0 / rewardMeans.size.toFloat
      let mut meanLength := (lengths.foldl (· + ·) 0).toFloat / lengths.size.toFloat
      if world.val > 1 then
        let t ← Distributed.allReduce ((Tensor.fromFloatArray #[meanReward, meanLength]).to device) .avg
        let v ← (t.to .CPU).toFloatArray
        meanReward := v[0]!
        meanLength := v[1]!
      print0 s!"Step {step}/{numSteps} | Average reward: {meanReward} | Average sequence length: {meanLength}"
      report (.reward step meanReward meanLength)
      let lrm := 1.0 - step.toFloat / numSteps.toFloat
      let grads ← TensorStruct.grads model
      (model, state) ← Optim.step o.setup { lrMultiplier := lrm, muonWeightDecay := o.weightDecay } model grads state
      if rank == 0 && ((step > 0 && step % o.saveEvery.val == 0) || step + 1 == numSteps) then
        Checkpoint.saveModel ((← Data.baseDir) / "chatrl_checkpoints" / (o.modelTag.getD s!"d{cfg.nLayer}")) model
          { step, valBpb := none, modelConfig := cfg, userConfig := o.user }

end Examples.NanoChat.ChatRL
