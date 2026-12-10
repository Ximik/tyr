/-
  Examples/Parity/NanoChatChatEval.lean

  Parity probe for `tests/suites/parity/tests/nanochat_chat_eval.py`. `--weights` is the
  reference's directory with `model.safetensors`, `config.json`, the
  tokenizer and the tasks' hub files. The request gives the dtype, the
  evaluation settings and, per task, its hub files and the order of its rows;
  the result has each task's `answers` and `passed`, and the accuracies as
  Float64 bit patterns.
-/
import Examples.Parity.Common
import Examples.NanoChat.ChatEval

namespace Examples.Parity.NanoChatChatEval

open Lean Tyr Tyr.Data.TaskClass Examples.NanoChat Examples.NanoChat.GPT

structure Source where
  name : String
  repo : String
  subset : String
  split : String
  order : Array Nat
  deriving FromJson

structure Settings where
  batch_size : Nat
  max_new_tokens : Nat
  num_samples : Nat
  temperature : Float
  top_k : Nat
  deriving FromJson

structure Request where
  dtype : String
  settings : Settings
  tasks : Array Source
  deriving FromJson

def parser : String → Except String (Json → Except String Tasks.Example)
  | "allenai/ai2_arc" => pure Tasks.arcOfRow?
  | "cais/mmlu" => pure Tasks.mmluOfRow?
  | "openai/gsm8k" => pure Tasks.gsm8kOfRow?
  | "openai/openai_humaneval" => pure Tasks.humanEvalOfRow?
  | r => throw s!"no task for {r}"

def run (cfg : Config) (dtype : DType) [Compute dtype] (device : Device) [DType.ConstantSupported dtype device]
    (request : Request) (args : Args) : IO Output := do
  let tok ← Tokenizer.load (args.weights / "tokenizer" / "tokenizer.tiktoken")
  let rope ← cfg.rope device
  let model ← GPT.load (← SafeTensors.Source.open (args.weights / "model.safetensors").toString) cfg dtype device
  let s := request.settings
  let pos (n : Nat) : IO PosNat := if h : 0 < n then pure ⟨n, h⟩ else throw <| IO.userError "a setting must be positive"
  let settings : ChatEval.Settings := {
    batchSize := ← pos s.batch_size, numSamples := ← pos s.num_samples, maxNewTokens := s.max_new_tokens
    temperature := s.temperature, topK := if h : 0 < s.top_k then some ⟨s.top_k, h⟩ else none }
  let mut fields : Array (String × Json) := #[]
  let mut accuracies : Array Float := #[]
  for t in request.tasks do
    let data ← Tasks.loadPreparedRows args.weights t.repo t.subset t.split (← IO.ofExcept (parser t.repo))
    let rows ← t.order.mapM fun i =>
      if h : i < data.size then pure (data.get ⟨i, h⟩) else throw <| IO.userError s!"{t.name} has no row {i}"
    let outcomes ← ChatEval.evaluate model rope tok (Dataset.ofArray rows) settings 0 1
    fields := fields ++ #[(s!"{t.name}.answers", toJson (outcomes.flatMap (·.answers))),
      (s!"{t.name}.passed", toJson #[outcomes.map fun o => if o.passed then 1 else 0])]
    accuracies := accuracies.push (← ChatEval.accuracy outcomes device)
  pure { json := Json.mkObj (("accuracy", toJson (accuracies.map (·.toBits.toNat))) :: fields.toList) }

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : Request ← IO.ofExcept (fromJson? json)
  let cfg ← IO.ofExcept (Config.ofJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile (args.weights / "config.json")))))
  match request.dtype with
  | "float32" => run cfg .Float32 device request args
  | "bfloat16" =>
    let support ← DType.BFloat16.acquireConstantSupport device
    let _ := support.down
    run cfg .BFloat16 device request args
  | other => throw <| IO.userError s!"nanochat computes in float32 or bfloat16, not '{other}'"

end Examples.Parity.NanoChatChatEval

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatChatEval.probe
