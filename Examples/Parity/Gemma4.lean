/-
  Examples/Parity/Gemma4.lean

  Parity probe for `tests/suites/parity/tests/gemma4.py` and `gemma4_moe.py`, the text model
  only; request and result as in `Examples.Parity.LM`.
-/
import Examples.Parity.LM
import Tyr.Model.Gemma4.ConfigIO
import Tyr.Model.Gemma4.Weights

namespace Examples.Parity.Gemma4

open Lean Tyr Tyr.Gemma4

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : LM.Request ← IO.ofExcept (fromJson? json)
  let dtype ← request.realDType
  let weights := args.weights.toString
  let cfg ← Config.loadFromPretrainedDir weights
  let inputs ← LM.Inputs.parse json device cfg.vocab_size
  let ⟨dtype, model⟩ ← part device "load" (Gemma4ForCausalLM.load weights cfg device (some dtype))
  have : DType.RealFloating dtype.val := inferInstance
  let ⟨_, generated⟩ ← part device "generate" (model.generate cfg inputs.prompts inputs.request.max_new_tokens .greedy (pad := inputs.pad))
  let logits ← part device "forced" (model.forcedLogitsByStep cfg inputs.prompts inputs.forced inputs.pad)
  speedPart args device (model.generate cfg inputs.prompts inputs.request.max_new_tokens .greedy (pad := inputs.pad))
  LM.output inputs.seq generated logits

end Examples.Parity.Gemma4

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.Gemma4.probe
