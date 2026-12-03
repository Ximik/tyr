/-
  Examples/NanoChat/ChatEval.lean

  nanochat's chat evaluation (`scripts/chat_eval.py`): multiple choice tasks
  scored by the largest logit among the choice letters after the prompt,
  generative tasks by sampling completions with the Engine, each rank taking
  every world-th problem (or batch of problems); and ChatCORE, the mean
  accuracy above each task's chance level.
-/
import Examples.NanoChat.Engine
import Examples.NanoChat.Tasks
import Examples.NanoChat.Tokenizer
import Tyr.Lib.Distributed

namespace Examples.NanoChat.ChatEval

open Lean Tyr Tyr.Tokenizer Tyr.Data.Task Tyr.Data.TaskClass Examples.NanoChat Examples.NanoChat.GPT

/-- A problem's answer (the chosen letter, or each completion) and whether it passed. -/
structure Outcome where
  answers : Array String
  passed : Bool

/-- The problems this rank evaluates: the first `n` in batches of `size`, every
`world`-th batch from `rank`'s. -/
private def batches (n size rank world : Nat) : Array (Nat × Nat) :=
  let count := (n + size - 1) / size
  ((Array.range count).filter (fun i => i % world == rank % world)).map fun i => (i * size, min ((i + 1) * size) n)

/-- `run_categorical_eval`: prompts padded with BOS into batches of
`batchSize`; each problem's answer is the letter with the largest logit at
its last prompt token. -/
def categorical {cfg : Config} {dtype : DType} {device : Device} [Compute dtype]
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (tok : BPETokenizer) (chat : ChatTokens) (data : Dataset Tasks.Example) (batchSize : PosNat)
    (maxProblems : Option Nat) (rank world : Nat) : IO (Array Outcome) := do
  let n := min data.size (maxProblems.getD data.size)
  let encode := Tyr.Tokenizer.encode tok
  let mut outcomes := #[]
  for (i0, i1) in batches n batchSize.val rank world do
    let examples := (Array.range (i1 - i0)).filterMap fun k =>
      if h : i0 + k < data.size then some (data.get ⟨i0 + k, h⟩) else none
    let prompts ← examples.mapM fun e =>
      if h : e.conversation.next = none then pure (renderForCompletion chat encode e.conversation h)
      else throw <| IO.userError "a problem ends with a user message"
    let width := prompts.foldl (fun w p => max w p.size) 0
    let B := prompts.size
    let ⟨hW⟩ ← if h : width ≤ cfg.rotaryLen then pure (PLift.up h) else
      throw <| IO.userError s!"a prompt of {width} tokens exceeds the rotary tables"
    let flat := prompts.flatMap fun p => (p ++ Array.replicate (width - p.size) chat.bos).map (·.toNat)
    let ids ← IO.ofExcept (Indices.ofArray? flat cfg.vocabSize)
    let ⟨hF⟩ ← if h : flat.size = B * width then pure (PLift.up h) else throw <| IO.userError "ragged batch"
    let logits ← m.forward rope ((ids.reshape #[B, width] (by simp [hF])).to device) hW
    let last ← IO.ofExcept (Indices.ofArray? (prompts.mapIdx fun k p => k * width + p.size - 1) (B * width))
    let rows := (((logits.reshape #[B * width, cfg.vocabSize]).indexSelectRows (last.to device)).to .CPU).toFloatArray
    for h : k in [:examples.size] do
      let e := examples[k]
      let .choice letters _ := e.grading | throw <| IO.userError "a categorical task without letters"
      let letterIds ← letters.mapM fun l => match encode l with
        | #[id] => pure id.toNat
        | _ => throw <| IO.userError s!"letter {l} is not a single token"
      let at_ := k * cfg.vocabSize
      let scores := letterIds.map fun id => rows[at_ + id]!
      let best := (Array.range scores.size).foldl (fun b j => if scores[j]! > scores[b]! then j else b) 0
      let answer := letters[best]!
      outcomes := outcomes.push { answers := #[answer], passed := ← Tasks.evaluate e answer }
  pure outcomes

/-- `run_generative_eval`: `numSamples` completions of each problem by the
Engine; a problem passes when any completion does. -/
def generative {cfg : Config} {dtype : DType} {device : Device} [Compute dtype] [DType.ConstantSupported dtype device]
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (tok : BPETokenizer) (chat : ChatTokens) (data : Dataset Tasks.Example) (numSamples : PosNat) (maxNewTokens : Nat)
    (temperature : Float) (topK : TopK) (maxProblems : Option Nat) (rank world : Nat) : IO (Array Outcome) := do
  let n := min data.size (maxProblems.getD data.size)
  let encode := Tyr.Tokenizer.encode tok
  let mut outcomes := #[]
  for (i, _) in batches n 1 rank world do
    let some e := if h : i < data.size then some (data.get ⟨i, h⟩) else none | continue
    let prompt ← if h : e.conversation.next = none then pure (renderForCompletion chat encode e.conversation h)
      else throw <| IO.userError "a problem ends with a user message"
    let (results, _) ← Engine.generateBatch m rope tok prompt numSamples maxNewTokens temperature topK
    let completions ← results.mapM fun r => IO.ofExcept (decode? tok (r.extract prompt.size r.size))
    let passed ← completions.anyM (Tasks.evaluate e)
    outcomes := outcomes.push { answers := completions, passed }
  pure outcomes

/-- The share of problems passed over all ranks. -/
def accuracy (outcomes : Array Outcome) (device : Device) : IO Float := do
  let passed := (outcomes.filter (·.passed)).size.toFloat
  let total := outcomes.size.toFloat
  if ← Distributed.isInitialized then
    let t ← Distributed.allReduce (Tensor.fromFloatArray #[passed, total] |>.to device) .sum
    let v := (t.to .CPU).toFloatArray
    pure (v[0]! / v[1]!)
  else pure (passed / total)

/-- The tasks of `chat_eval`, with their chance accuracy. -/
def tasks : List (String × Float) :=
  [("ARC-Easy", 0.25), ("ARC-Challenge", 0.25), ("MMLU", 0.25), ("GSM8K", 0.0), ("HumanEval", 0.0)]

def load (base : System.FilePath) : String → IO (Dataset Tasks.Example)
  | "HumanEval" => Tasks.humanEval base
  | "MMLU" => Tasks.mmlu base "test"
  | "ARC-Easy" => Tasks.arc base "ARC-Easy" "test"
  | "ARC-Challenge" => Tasks.arc base "ARC-Challenge" "test"
  | "GSM8K" => Tasks.gsm8k base "main" "test"
  | name => throw <| IO.userError s!"unknown task {name}"

/-- The evaluation settings of `run_chat_eval`. -/
structure Settings where
  batchSize : PosNat := ⟨1, by decide⟩
  numSamples : PosNat := ⟨1, by decide⟩
  maxNewTokens : Nat := 512
  temperature : Float := 0.0
  topK : TopK := some ⟨50, by decide⟩
  maxProblems : Option Nat := none

/-- `run_chat_eval`: the outcomes of a task's problems by its kind of evaluation. -/
def evaluate {cfg : Config} {dtype : DType} {device : Device} [Compute dtype] [DType.ConstantSupported dtype device]
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (tok : BPETokenizer) (data : Dataset Tasks.Example) (s : Settings) (rank world : Nat) : IO (Array Outcome) := do
  let chat ← IO.ofExcept (Tokenizer.chatTokens tok)
  let kind ← if h : 0 < data.size then pure (data.get ⟨0, h⟩).grading.evalType
    else throw <| IO.userError "a task without problems"
  match kind with
  | some .categorical => categorical m rope tok chat data s.batchSize s.maxProblems rank world
  | some .generative =>
    generative m rope tok chat data s.numSamples s.maxNewTokens s.temperature s.topK s.maxProblems rank world
  | none => throw <| IO.userError "a task without evaluation"

/-- ChatCORE: the mean over tasks of `(accuracy - chance) / (1 - chance)`. -/
def chatCore (results : List (String × Float)) : Float :=
  let centered := results.map fun (name, acc) =>
    let chance := (tasks.lookup name).getD 0.0
    (acc - chance) / (1.0 - chance)
  centered.foldl (· + ·) 0.0 / results.length.toFloat

end Examples.NanoChat.ChatEval
