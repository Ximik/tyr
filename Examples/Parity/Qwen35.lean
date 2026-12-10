/-
  Examples/Parity/Qwen35.lean

  Parity probe for `tests/suites/parity/tests/qwen35.py`, the text model only; request and
  result as in `Examples.Parity.LM`.
-/
import Examples.Parity.LM
import Tyr.Model.Qwen35.ConfigIO
import Tyr.Model.Qwen35.Weights

namespace Examples.Parity.Qwen35

open Lean Tyr Tyr.Qwen35

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : LM.Request ← IO.ofExcept (fromJson? json)
  let dtype ← request.realDType
  let weights := args.weights.toString
  let cfg ← Config.loadFromPretrainedDir weights
  let inputs ← LM.Inputs.parse json device cfg.vocab_size
  let ⟨dtype, model⟩ ← part device "load" (Qwen35ForCausalLM.load weights cfg device (some dtype))
  have : DType.RealFloating dtype.val := inferInstance
  let ⟨_, generated⟩ ← part device "generate" (model.generateGreedy cfg inputs.prompts inputs.request.max_new_tokens (pad := inputs.pad))
  let logits ← part device "forced" (model.forcedLogitsByStep cfg inputs.prompts inputs.forced inputs.pad)
  speedPart args device (model.generateGreedy cfg inputs.prompts inputs.request.max_new_tokens (pad := inputs.pad))
  LM.output inputs.seq generated logits

end Examples.Parity.Qwen35

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.Qwen35.probe
