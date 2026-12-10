/-
  Examples/Parity/Qwen25Omni.lean

  Parity probe for `tests/suites/parity/tests/qwen25omni.py`, the thinker's text model only;
  request and result as in `Examples.Parity.LM`.
-/
import Examples.Parity.LM
import Tyr.Model.Qwen25Omni

namespace Examples.Parity.Qwen25Omni

open Lean Tyr Tyr.Qwen25Omni

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : LM.Request ← IO.ofExcept (fromJson? json)
  let dtype ← request.realDType
  unless dtype.val == .Float32 do
    throw <| IO.userError s!"Qwen25OmniForCausalLM computes in float32 only; the request asks for '{request.dtype}'"
  let weights := args.weights.toString
  let cfg ← Config.loadFromPretrainedDir weights
  let inputs ← LM.Inputs.parse json device cfg.vocab_size
  let model ← part device "load" (Qwen25OmniForCausalLM.load weights cfg device)
  let ⟨_, generated⟩ ← part device "generate" (model.generateGreedy inputs.prompts inputs.request.max_new_tokens (pad := inputs.pad))
  let logits ← part device "forced" (model.forcedLogitsByStep inputs.prompts inputs.forced inputs.pad)
  speedPart args device (model.generateGreedy inputs.prompts inputs.request.max_new_tokens (pad := inputs.pad))
  LM.output inputs.seq generated logits

end Examples.Parity.Qwen25Omni

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.Qwen25Omni.probe
