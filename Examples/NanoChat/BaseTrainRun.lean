/-
  Examples/NanoChat/BaseTrainRun.lean

  nanochat's `scripts/base_train.py`: pretrain the GPT of a given depth on the
  parquet shards under the base directory, with the tokenizer in
  `<base>/tokenizer/`, evaluating validation bits per byte and saving
  checkpoints to `<base>/base_checkpoints/<tag>/`.
-/
import Examples.NanoChat.BaseTrain
import Examples.NanoChat.BaseEval
import Examples.NanoChat.Bpb
import Examples.NanoChat.Checkpoint
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Examples.NanoChat.Tokenizer
import Tyr.Lib.Train.Pipeline
import Tyr.Lib.Text.Decimal

namespace Examples.NanoChat.BaseTrainRun

open Lean Tyr Tyr.Tokenizer Examples.NanoChat Examples.NanoChat.GPT

/-- The options of `base_train.py` tyr implements, and `--dtype` for the
compute dtype that upstream detects. -/
def options : List String := [
  "device-type", "dtype", "depth", "aspect-ratio", "head-dim", "max-seq-len", "window-pattern",
  "num-iterations", "target-flops", "target-param-data-ratio", "device-batch-size", "total-batch-size",
  "embedding-lr", "unembedding-lr", "weight-decay", "matrix-lr", "scalar-lr", "warmup-steps",
  "warmdown-ratio", "final-lr-frac", "resume-from-step", "eval-every", "eval-tokens",
  "core-metric-every", "core-metric-max-per-task", "sample-every", "save-every", "model-tag", "run"]

structure Options where
  device : DeviceKind
  dtype : DType
  args : BaseTrain.Args
  deviceBatchSize : Nat
  resumeFromStep : Option Nat
  evalEvery : Option PosNat
  coreMetricEvery : Option PosNat
  coreMetricMaxPerTask : Option Nat
  sampleEvery : Option PosNat
  evalTokens : Nat
  saveEvery : Option PosNat
  modelTag : Option String
  user : Json

private def positive (n : Int) : Option PosNat :=
  if h : 0 < n.toNat then some ⟨n.toNat, h⟩ else none

/-- `vars(args)`: each option's value under upstream's name. -/
def userConfig (a : Cli.Args) : Except String Json := do
  let int (name : String) (d : Int) : Except String (String × Json) := do
    pure (name.replace "-" "_", toJson (← a.int name d))
  let float (name : String) (d : Float) : Except String (String × Json) := do
    pure (name.replace "-" "_", ← Text.Decimal.floatJson (← a.float name d))
  let str (name d : String) : String × Json := (name.replace "-" "_", toJson (a.string name d))
  let tag := a.string "model-tag" ""
  pure <| Json.mkObj [str "run" "dummy", str "device-type" "cpu", str "dtype" "float32",
    ← int "depth" 20, ← int "aspect-ratio" 64, ← int "head-dim" 128, ← int "max-seq-len" 2048,
    str "window-pattern" "SSSL", ← int "num-iterations" (-1), ← float "target-flops" (-1.0),
    ← float "target-param-data-ratio" 12.0, ← int "device-batch-size" 32, ← int "total-batch-size" (-1),
    ← float "embedding-lr" 0.3, ← float "unembedding-lr" 0.008, ← float "weight-decay" 0.28,
    ← float "matrix-lr" 0.02, ← float "scalar-lr" 0.5, ← int "warmup-steps" 40, ← float "warmdown-ratio" 0.65,
    ← float "final-lr-frac" 0.05, ← int "resume-from-step" (-1), ← int "eval-every" 250,
    ← int "eval-tokens" (80 * 524288), ← int "core-metric-every" 2000, ← int "core-metric-max-per-task" 500,
    ← int "sample-every" 2000, ← int "save-every" (-1),
    ("model_tag", if tag.isEmpty then Json.null else toJson tag)]

def Options.parse (argv : List String) : Except String Options := do
  let a ← Cli.parse argv options
  let deviceName := a.string "device-type" "cpu"
  let some device := DeviceKind.ofString? deviceName | throw s!"--device-type: unknown device '{deviceName}'"
  let dtype ← match a.string "dtype" "float32" with
    | "float32" => pure DType.Float32
    | "bfloat16" => pure DType.BFloat16
    | d => throw s!"--dtype: '{d}' is neither float32 nor bfloat16"
  let numIterations ← a.int "num-iterations" (-1)
  let targetFlops ← a.float "target-flops" (-1.0)
  let ratio ← a.float "target-param-data-ratio" 12.0
  if numIterations ≤ 0 && targetFlops ≤ 0 && ratio ≤ 0 then throw "no training horizon"
  let horizon : BaseTrain.Horizon :=
    if numIterations > 0 then .iterations numIterations.toNat
    else if targetFlops > 0 then .flops targetFlops else .ratio
  let totalBatchSize ← a.int "total-batch-size" (-1)
  let args : BaseTrain.Args := {
    depth := ← a.nat "depth" 20, aspectRatio := ← a.nat "aspect-ratio" 64, headDim := ← a.nat "head-dim" 128
    maxSeqLen := ← a.nat "max-seq-len" 2048
    windowPattern := ← GPT.Config.parseWindowPattern (a.string "window-pattern" "SSSL")
    horizon, targetParamDataRatio := ratio
    totalBatchSize := if totalBatchSize > 0 then some totalBatchSize.toNat else none
    embeddingLr := ← a.float "embedding-lr" 0.3, unembeddingLr := ← a.float "unembedding-lr" 0.008
    weightDecay := ← a.float "weight-decay" 0.28, matrixLr := ← a.float "matrix-lr" 0.02
    scalarLr := ← a.float "scalar-lr" 0.5, warmupSteps := ← a.nat "warmup-steps" 40
    warmdownRatio := ← a.float "warmdown-ratio" 0.65, finalLrFrac := ← a.float "final-lr-frac" 0.05 }
  let resume ← a.int "resume-from-step" (-1)
  let tag := a.string "model-tag" ""
  pure {
    device, dtype, args, deviceBatchSize := ← a.nat "device-batch-size" 32
    resumeFromStep := if resume ≥ 0 then some resume.toNat else none
    evalEvery := positive (← a.int "eval-every" 250), evalTokens := ← a.nat "eval-tokens" (80 * 524288)
    coreMetricEvery := positive (← a.int "core-metric-every" 2000)
    coreMetricMaxPerTask := (positive (← a.int "core-metric-max-per-task" 500)).map (·.val)
    sampleEvery := positive (← a.int "sample-every" 2000)
    saveEvery := positive (← a.int "save-every" (-1)), modelTag := if tag.isEmpty then none else some tag
    user := ← userConfig a }

/-- The indices of `rows` token rows of `seq` tokens on `device`. -/
private def toIndices (rows : Array (Array UInt32)) (batch seq vocab : Nat) (device : Device) :
    IO (Indices #[batch, seq] vocab device) := do
  let flat := (rows.flatMap id).map (·.toNat)
  let ids ← IO.ofExcept (Indices.ofArray? flat vocab)
  let ⟨h⟩ ← if h : flat.size = batch * seq then pure (PLift.up h) else
    throw <| IO.userError s!"{flat.size} tokens where {batch * seq} are expected"
  pure ((ids.reshape #[batch, seq] (by simp [h])).to device)

private def ema (smooth loss : Float) : Float := 0.9 * smooth + (1.0 - 0.9) * loss

/-- What the loop logs: the debiased smoothed training loss after a step, and
the validation bits per byte at a step. -/
inductive Event where
  | trainLoss (step : Nat) (loss : Float)
  | valBpb (step : Nat) (bpb : Float)
  | coreMetric (step : Nat) (value : Float)

def train (o : Options) (report : Event → IO Unit := fun _ => pure ()) : IO Unit :=
    Train.Pipeline.withTorchrun fun launch => do
  let world : PosNat ← if h : 0 < launch.worldSize then pure ⟨launch.worldSize, h⟩ else
    throw <| IO.userError "WORLD_SIZE must be positive"
  let device ← Train.Pipeline.acquireTrainingDevice o.device launch.localRank (launch.worldSize > 1)
  let master := launch.rank == 0
  let print0 (s : String) : IO Unit := if master then IO.println s else pure ()
  Tyr.manualSeed 42
  let base ← Data.baseDir
  let tok ← Tokenizer.load (base / "tokenizer" / "tokenizer.tiktoken")
  let plan ← IO.ofExcept (BaseTrain.plan o.args tok.vocabSize)
  match o.dtype with
  | .Float32 =>
    run (dtype := .Float32) o plan launch.rank world device base tok print0 report (some ⟨inferInstance⟩)
  | .BFloat16 =>
    if device == .CPU then
      run (dtype := .BFloat16) o plan launch.rank world .CPU base tok print0 report (some ⟨inferInstance⟩)
    else if o.sampleEvery.isSome then
      throw <| IO.userError "sampling uses a KV cache, which allocates bfloat16 on the CPU only"
    else run (dtype := .BFloat16) o plan launch.rank world device base tok print0 report none
  | d => throw <| IO.userError s!"unsupported compute dtype {d}"
where
  run {dtype : DType} [Compute dtype] (o : Options) (plan : BaseTrain.Plan) (rank : Nat) (world : PosNat)
      (device : Device) (base : System.FilePath) (tok : BPETokenizer) (print0 : String → IO Unit)
      (report : Event → IO Unit) (constants : Option (PLift (DType.ConstantSupported dtype device))) :
      IO Unit := do
    let cfg := plan.config
    let tokenBytes ← TokenBytes.load (base / "tokenizer" / "token_bytes.safetensors") cfg.vocabSize device
    let B := o.deviceBatchSize
    let T := o.args.maxSeqLen
    let ⟨hT⟩ ← if h : T ≤ cfg.rotaryLen then pure (PLift.up h) else
      throw <| IO.userError "max-seq-len exceeds the rotary tables"
    let worldTokens := B * T * world.val
    if worldTokens == 0 || plan.totalBatchSize % worldTokens != 0 then
      throw <| IO.userError s!"total_batch_size ({plan.totalBatchSize}) must be a multiple of {worldTokens}"
    let gradAccum := plan.totalBatchSize / worldTokens
    let rope ← cfg.rope device
    let tag := o.modelTag.getD s!"d{o.args.depth}"
    let ckptDir := base / "base_checkpoints" / tag
    let setup := plan.setup o.args
    let sh ← IO.ofExcept (Optim.Sharding.make? cfg world rank)
    let mut model ← GPT.init cfg dtype device
    let mut state := Optim.State.init sh model
    let mut step := 0
    let mut valBpb : Option Float := none
    let mut minValBpb : Option Float := none
    let mut smoothLoss := 0.0
    let mut trainingTime := 0.0
    let mut resumeAfter : Option Data.Loader.DocumentPosition := none
    let mut applied := BaseTrain.initialSchedule plan
    if let some s := o.resumeFromStep then
      print0 s!"Resuming optimization from step {s}"
      let m ← Checkpoint.loadMeta ckptDir s
      model ← Checkpoint.loadModel ckptDir s cfg dtype device
      (state, applied) ← Checkpoint.loadOptim ckptDir s (Optim.State.init sh model) m.step
      step := m.step
      valBpb := m.valBpb
      let some t := m.train | throw <| IO.userError s!"step {s} is not a base training checkpoint"
      minValBpb := t.loop.minValBpb
      smoothLoss := t.loop.smoothTrainLoss
      trainingTime := t.loop.totalTrainingTime
      resumeAfter := t.dataloader
    print0 s!"Total batch size {plan.totalBatchSize} => gradient accumulation steps: {gradAccum}"
    let mut loader ← Data.loader base tok .train rank world resumeAfter
    let (x0, y0, p0, l0) ← Data.batch loader B T
    let mut x := x0
    let mut y := y0
    let mut position := p0
    loader := l0
    let n := plan.numIterations
    repeat
      let last := step == n
      if let some every := o.evalEvery then
        if last || step % every.val == 0 then
          let evalSteps := o.evalTokens / worldTokens
          let valRef ← IO.mkRef (← Data.loader base tok .val rank world)
          let next : IO (Bpb.Batch B T cfg.vocabSize device) := do
            let (vx, vy, _, vl) ← Data.batch (← valRef.get) B T
            valRef.set vl
            pure { inputs := ← toIndices vx B T cfg.vocabSize device, targets := ← toIndices vy B T cfg.vocabSize device }
          let bpb ← Bpb.evaluate model rope hT tokenBytes next evalSteps
          print0 s!"Step {step} | Validation bpb: {bpb}"
          report (.valBpb step bpb)
          valBpb := some bpb
          if minValBpb.all (bpb < ·) then minValBpb := some bpb
      if let some every := o.coreMetricEvery then
        if last || (step > 0 && step % every.val == 0) then
          let r ← BaseEval.evaluateCore model rope tok base o.coreMetricMaxPerTask rank world.val
          print0 s!"Step {step} | CORE metric: {r.coreMetric}"
          report (.coreMetric step r.coreMetric)
      if let some every := o.sampleEvery then
        if rank == 0 && (last || (step > 0 && step % every.val == 0)) then
          let some ⟨_⟩ := constants | throw <| IO.userError "sampling needs constants of the compute dtype"
          for sample in ← BaseEval.samples model rope tok do print0 sample
      if last || (step > 0 && some step != o.resumeFromStep && o.saveEvery.any (step % ·.val == 0)) then
        Checkpoint.save ckptDir model state applied {
          step, valBpb, modelConfig := cfg, userConfig := o.user
          train := some { deviceBatchSize := B, maxSeqLen := T, totalBatchSize := plan.totalBatchSize
                          dataloader := some position
                          loop := { minValBpb, smoothTrainLoss := smoothLoss, totalTrainingTime := trainingTime } } }
      if last then break
      let t0 ← IO.monoNanosNow
      let mut trainLoss := 0.0
      for _ in [:gradAccum] do
        let logits ← model.forward rope (← toIndices x B T cfg.vocabSize device) hT
        let ⟨hRows⟩ ← if h : 0 < B * T then pure (PLift.up h) else throw <| IO.userError "empty batch"
        let loss := GPT.loss logits (← toIndices y B T cfg.vocabSize device) hRows
        trainLoss := Tensor.item loss
        Tensor.backwardLoss (Tensor.divScalar loss gradAccum.toFloat)
        let (nx, ny, np, nl) ← Data.batch loader B T
        x := nx
        y := ny
        position := np
        loader := nl
      let sched := BaseTrain.schedule o.args plan step
      let grads ← TensorStruct.grads model
      (model, state) ← Optim.step setup sched model grads state
      applied := sched
      let dt := (← IO.monoNanosNow) - t0
      smoothLoss := ema smoothLoss trainLoss
      let debiased := smoothLoss / (1.0 - Float.pow 0.9 (step + 1).toFloat)
      report (.trainLoss step debiased)
      if step > 10 then trainingTime := trainingTime + dt.toFloat / 1e9
      print0 s!"step {step}/{n} | loss: {debiased} | lrm: {sched.lrMultiplier} | dt: {dt.toFloat / 1e6}ms | epoch: {position.epoch} pq: {position.file} rg: {position.rowGroup}"
      step := step + 1
    if let some v := minValBpb then print0 s!"Minimum validation bpb: {v}"

end Examples.NanoChat.BaseTrainRun
