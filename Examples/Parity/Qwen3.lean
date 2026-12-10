/-
  Examples/Parity/Qwen3.lean

  Parity probe for `tests/suites/parity/tests/qwen3.py`; request and result as in
  `Examples.Parity.LM`.
-/
import Examples.Parity.LM
import Tyr.Model.Qwen3

namespace Examples.Parity.Qwen3

open Lean Tyr Tyr.Qwen3

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : LM.Request ← IO.ofExcept (fromJson? json)
  let dtype ← request.realDType
  unless dtype.val == .Float32 do
    throw <| IO.userError s!"Qwen3ForCausalLM computes in float32 only; the request asks for '{request.dtype}'"
  let weights := args.weights.toString
  let cfg ← Config.loadFromPretrainedDir weights
  let inputs ← LM.Inputs.parse json device cfg.vocab_size
  let model ← part device "load" (Qwen3ForCausalLM.load weights cfg device)
  let ⟨_, generated⟩ ← part device "generate" (model.generateGreedy inputs.prompts inputs.request.max_new_tokens (pad := inputs.pad))
  let logits ← part device "forced" (model.forcedLogitsByStep inputs.prompts inputs.forced inputs.pad)
  speedPart args device (model.generateGreedy inputs.prompts inputs.request.max_new_tokens (pad := inputs.pad))
  LM.output inputs.seq generated logits

end Examples.Parity.Qwen3

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.Qwen3.probe
