/-
  Examples/NanoChat/BaseEval.lean

  nanochat's `scripts/base_eval.py`: a base checkpoint's CORE metric, bits
  per byte on the training and validation shards, and samples. Each CORE
  task's examples are shuffled by `TaskClass.shuffle` with seed 1337
  (upstream shuffles with Python's `random`) before `max-per-task`.
-/
import Examples.NanoChat.Bpb
import Examples.NanoChat.Checkpoint
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Examples.NanoChat.Engine
import Examples.NanoChat.Eval.COREData
import Examples.NanoChat.Tokenizer
import Tyr.Lib.Train.Pipeline

namespace Examples.NanoChat.BaseEval

open Lean Tyr Tyr.Tokenizer Examples.NanoChat Examples.NanoChat.GPT Examples.NanoChat.Eval

structure CoreResults where
  /-- Accuracy and centered accuracy by task label, in `core.yaml`'s order. -/
  results : Array (String × Float × Float)
  coreMetric : Float

/-- `evaluate_core`; `order task n` orders a task's `n` examples, `fewshot
task i` overrides the few-shot examples of its example `i`, and `onExample`
receives each example this rank scores. -/
def evaluateCore {cfg : Config} {dtype : DType} {device : Device} [Compute dtype]
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (tok : BPETokenizer) (base : System.FilePath) (maxPerTask : Option Nat) (rank world : Nat)
    (order : String → Nat → Array Nat := fun _ n => Tyr.Data.TaskClass.shuffle (Array.range n) 1337)
    (fewshot : Option (String → Nat → Array Nat) := none) (print0 : String → IO Unit := fun _ => pure ())
    (onExample : String → Nat → Bool → IO Unit := fun _ _ _ => pure ()) : IO CoreResults := do
  let bundle ← COREData.ensureBundle base
  let tasks ← COREData.loadConfig bundle
  let baselines ← COREData.loadBaselines bundle
  let bos ← IO.ofExcept (match tok.specialId? "<|bos|>" with
    | some b => .ok b
    | none => .error "the tokenizer has no <|bos|>")
  let mut results := #[]
  for task in tasks do
    let all ← COREData.loadData bundle task
    let data := (order task.label all.size).filterMap (all[·]?)
    let data := match maxPerTask with
      | some n => data.extract 0 n
      | none => data
    let shots := match fewshot with
      | some f => f task.label
      | none => if task.numFewshot == 0 then fun _ => #[] else CORE.fewshotOf data.size task.numFewshot
    let acc ← CORE.evaluateTask m rope tok bos task data shots rank world (onExample task.label)
    let some b := baselines.lookup task.label | throw <| IO.userError s!"no random baseline for {task.label}"
    let c := CORE.centered acc b
    print0 s!"Evaluating: {task.label} ({task.numFewshot}-shot) accuracy: {acc} | centered: {c}"
    results := results.push (task.label, acc, c)
  pure { results, coreMetric := results.foldl (· + ·.2.2) 0.0 / results.size.toFloat }

/-- The prompts the base model completes. -/
def prompts : Array String := #[
  "The capital of France is", "The chemical symbol of gold is", "If yesterday was Friday, then tomorrow will be",
  "The opposite of hot is", "The planets of the solar system are:", "My favorite color is",
  "If 5*x + 3 = 13, then x is"]

/-- Each prompt after BOS completed greedily with 16 tokens, decoded with it. -/
def samples {cfg : Config} {dtype : DType} {device : Device} [Compute dtype] [DType.ConstantSupported dtype device]
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (tok : BPETokenizer) : IO (Array String) := do
  let some bos := tok.specialId? "<|bos|>" | throw <| IO.userError "the tokenizer has no <|bos|>"
  prompts.mapM fun p => do
    let (rows, _) ← Engine.generateBatch m rope tok (#[bos] ++ encode tok p) ⟨1, by decide⟩ 16 0.0 none
    IO.ofExcept (decode? tok rows[0]!)

structure Options where
  core : Bool
  bpb : Bool
  sample : Bool
  modelTag : Option String
  step : Option Nat
  maxPerTask : Option Nat
  deviceBatchSize : PosNat
  splitTokens : Nat
  device : Option DeviceKind

def Options.parse (argv : List String) : Except String Options := do
  let a ← Cli.parse argv ["eval", "model-tag", "step", "max-per-task", "device-batch-size", "split-tokens", "device-type"]
  let modes := (a.string "eval" "core,bpb,sample").splitOn "," |>.map (·.trimAscii.toString)
  if let some bad := modes.find? (!["core", "bpb", "sample"].contains ·) then throw s!"Invalid eval mode: {bad}"
  let step ← a.int "step" (-1)
  let maxPerTask ← a.int "max-per-task" (-1)
  let tag := a.string "model-tag" ""
  let b ← a.nat "device-batch-size" 32
  let ⟨hB⟩ ← if h : 0 < b then pure (PLift.up h) else throw "--device-batch-size must be positive"
  pure { core := modes.contains "core", bpb := modes.contains "bpb", sample := modes.contains "sample"
         modelTag := if tag.isEmpty then none else some tag, step := if step ≥ 0 then some step.toNat else none
         maxPerTask := if maxPerTask > 0 then some maxPerTask.toNat else none, deviceBatchSize := ⟨b, hB⟩
         splitTokens := ← a.nat "split-tokens" (40 * 524288), device := ← a.deviceType }

def evaluate {cfg : Config} {dtype : DType} {device : Device} [Compute dtype] [DType.ConstantSupported dtype device]
    (o : Options) (m : GPT (device := device) cfg dtype) (tok : BPETokenizer) (base : System.FilePath)
    (step rank : Nat) (world : PosNat) : IO Unit := do
  let print0 (s : String) : IO Unit := if rank == 0 then IO.println s else pure ()
  let rope ← cfg.rope device
  if o.sample && rank == 0 then
    for s in ← samples m rope tok do print0 s
  if o.bpb then
    let T := cfg.sequenceLen
    let ⟨hT⟩ ← if h : T ≤ cfg.rotaryLen then pure (PLift.up h) else throw <| IO.userError "sequence_len exceeds the rotary tables"
    let tokenBytes ← TokenBytes.load (base / "tokenizer" / "token_bytes.safetensors") cfg.vocabSize device
    let perStep := o.deviceBatchSize.val * T * world.val
    let steps := o.splitTokens / perStep
    for split in [Data.Split.train, .val] do
      let loader ← IO.mkRef (← Data.loader base tok split rank world)
      let next : IO (Bpb.Batch o.deviceBatchSize.val T cfg.vocabSize device) := do
        let (x, y, _, l) ← Data.batch (← loader.get) o.deviceBatchSize.val T
        loader.set l
        let toIdx (rows : Array (Array UInt32)) : IO (Indices #[o.deviceBatchSize.val, T] cfg.vocabSize device) := do
          let flat := (rows.flatMap id).map (·.toNat)
          let ids ← IO.ofExcept (Indices.ofArray? flat cfg.vocabSize)
          if h : flat.size = o.deviceBatchSize.val * T then pure ((ids.reshape #[o.deviceBatchSize.val, T] (by simp [h])).to device)
          else throw <| IO.userError "ragged batch"
        pure { inputs := ← toIdx x, targets := ← toIdx y }
      let bpb ← Bpb.evaluate m rope hT tokenBytes next steps
      print0 s!"{if split == .train then "train" else "val"} bpb: {bpb}"
  if o.core then
    let r ← evaluateCore m rope tok base o.maxPerTask rank world.val (print0 := print0)
    if rank == 0 then
      let pad (s : String) (n : Nat) := s.pushn ' ' (n - s.length)
      let lines := r.results.toList.map fun (l, a, c) => s!"{pad l 35}, {pad (toString a) 10}, {pad (toString c) 10}"
      let csv := String.intercalate "\n" ([s!"{pad "Task" 35}, {pad "Accuracy" 10}, {pad "Centered" 10}"] ++ lines
        ++ [s!"{pad "CORE" 35}, {pad "" 10}, {pad (toString r.coreMetric) 10}"]) ++ "\n"
      let s := toString step
      let path := base / "base_eval" / s!"base_model_{"".pushn '0' (6 - s.length) ++ s}.csv"
      IO.FS.createDirAll (base / "base_eval")
      IO.FS.writeFile path csv
      print0 s!"CORE metric: {r.coreMetric}"

def run (o : Options) : IO Unit := Train.Pipeline.withTorchrun fun launch => do
  let world : PosNat ← if h : 0 < launch.worldSize then pure ⟨launch.worldSize, h⟩ else
    throw <| IO.userError "WORLD_SIZE must be positive"
  let kind ← match o.device with
    | some d => pure d
    | none => Cli.autodetect
  let device ← Train.Pipeline.acquireTrainingDevice kind launch.localRank (launch.worldSize > 1)
  let base ← Data.baseDir
  let (dir, step) ← Checkpoint.locate base .base o.modelTag o.step
  let cfg := (← Checkpoint.loadMeta dir step).modelConfig
  let tok ← Tokenizer.load (base / "tokenizer" / "tokenizer.tiktoken")
  match (← IO.getEnv "NANOCHAT_DTYPE").getD "float32" with
  | "float32" => evaluate o (← Checkpoint.loadModel dir step cfg .Float32 device) tok base step launch.rank world
  | "bfloat16" =>
    if device == .CPU then evaluate o (← Checkpoint.loadModel dir step cfg .BFloat16 .CPU) tok base step launch.rank world
    else throw <| IO.userError "sampling uses a KV cache, which allocates bfloat16 on the CPU only"
  | other => throw <| IO.userError s!"NANOCHAT_DTYPE: '{other}' is neither float32 nor bfloat16"

end Examples.NanoChat.BaseEval
