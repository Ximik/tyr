/-
  Examples/Parity/Laguna.lean

  Parity probe for `tests/suites/parity/tests/laguna.py`; request and result as in
  `Examples.Parity.LM`. The model runs in the checkpoint's dtype.
-/
import Examples.Parity.LM
import Tyr.Model.Laguna.ConfigIO
import Tyr.Model.Laguna.Weights

namespace Examples.Parity.Laguna

open Lean Tyr Tyr.Laguna

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let weights := args.weights.toString
  let cfg ← Config.loadFromPretrainedDir weights (packed := decide device.IsCuda)
  let inputs ← LM.Inputs.parse json device cfg.vocab_size
  let ⟨dtype, model⟩ ← part device "load" (LagunaForCausalLM.load weights cfg device)
  unless DType.ofString? inputs.request.dtype == some dtype.val do
    throw <| IO.userError s!"the checkpoint loads as {dtype.val}; the request asks for '{inputs.request.dtype}'"
  have : DType.RealFloating dtype.val := inferInstance
  let ⟨_, generated⟩ ← part device "generate" (model.generate cfg inputs.prompts inputs.request.max_new_tokens .greedy #[] inputs.pad)
  let logits ← part device "forced" (model.forcedLogitsByStep cfg inputs.prompts inputs.forced inputs.pad)
  speedPart args device (model.generate cfg inputs.prompts inputs.request.max_new_tokens .greedy #[] inputs.pad)
  LM.output inputs.seq generated logits

end Examples.Parity.Laguna

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.Laguna.probe
