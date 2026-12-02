/-
  Examples/Parity/NanoChatCore.lean

  Parity probe for `tests/suites/parity/tests/nanochat_core.py`. `--weights` is the base
  directory with `model.safetensors`, `config.json`, the tokenizer and
  `eval_bundle/`. The request gives the dtype and, per task label, the order
  of its examples and each example's few-shot examples; the result is each
  example's correctness in evaluation order and the accuracies, centered
  accuracies and CORE metric as Float64 bit patterns.
-/
import Examples.Parity.Common
import Examples.NanoChat.BaseEval

namespace Examples.Parity.NanoChatCore

open Lean Tyr Examples.NanoChat Examples.NanoChat.GPT

structure Request where
  dtype : String
  order : Std.HashMap String (Array Nat)
  fewshot : Std.HashMap String (Array (Array Nat))

instance : FromJson Request where
  fromJson? j := do
    let table {α : Type} [FromJson α] (key : String) : Except String (Std.HashMap String α) := do
      let obj ← j.getObjVal? key
      let some kvs := (obj.getObj?).toOption | throw s!"{key} is not an object"
      kvs.foldlM (init := {}) fun m k v => do pure (m.insert k (← fromJson? v))
    pure { dtype := ← j.getObjValAs? String "dtype", order := ← table "order", fewshot := ← table "fewshot" }

private def bits (xs : Array Float) : Json := toJson (xs.map (·.toBits.toNat))

def run (cfg : Config) (dtype : DType) [Compute dtype] (device : Device) (r : Request) (args : Args) : IO Output := do
  let tok ← Tokenizer.load (args.weights / "tokenizer" / "tokenizer.tiktoken")
  let rope ← cfg.rope device
  let model ← GPT.load (← SafeTensors.Source.open (args.weights / "model.safetensors").toString) cfg dtype device
  let correct ← IO.mkRef (#[] : Array Nat)
  let res ← BaseEval.evaluateCore model rope tok args.weights none 0 1
    (order := fun label _ => r.order.getD label #[])
    (fewshot := some fun label i => (r.fewshot.getD label #[])[i]?.getD #[])
    (onExample := fun _ _ ok => correct.modify (·.push (if ok then 1 else 0)))
  pure { json := Json.mkObj [("correct", toJson #[← correct.get]),
           ("accuracy", bits (res.results.map (·.2.1))), ("centered", bits (res.results.map (·.2.2))),
           ("core", bits #[res.coreMetric])] }

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let r : Request ← IO.ofExcept (fromJson? json)
  let cfg ← IO.ofExcept (Config.ofJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile (args.weights / "config.json")))))
  match r.dtype with
  | "float32" => run cfg .Float32 device r args
  | "bfloat16" => run cfg .BFloat16 device r args
  | other => throw <| IO.userError s!"nanochat computes in float32 or bfloat16, not '{other}'"

end Examples.Parity.NanoChatCore

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatCore.probe
