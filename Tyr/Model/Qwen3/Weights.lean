/-
  Tyr/Model/Qwen3/Weights.lean

  Pretrained weight loading for standalone Qwen3 causal-LM.
-/
import Tyr.Core.Typed
import Tyr.IO.Log
import Tyr.IO.SafeTensors.Source
import Tyr.Model.Qwen.Weights
import Tyr.Model.Qwen3.Model

namespace Tyr.Qwen3

variable {device : Device}
open Tyr.SafeTensors (Source)

namespace Qwen3ForCausalLM

/-- Load Qwen3 causal-LM from a SafeTensors file or a directory of shards.
    Falls back to tied embeddings if `lm_head.weight` is absent. -/
def load (path : System.FilePath) (cfg : Config := Config.qwen3_4B)
    (device : Device := .CPU) : IO (Qwen3ForCausalLM (device := device) cfg) := do
  let src ← Source.open path
  let model ← Qwen.loadQwen3Model (device := device) src cfg true

  let lmHeadOpt ← src.load? "lm_head.weight" #[cfg.vocab_size, cfg.hidden_size] device
  let (lmHead, tieWordEmbeddings) ←
    match lmHeadOpt with
    | some ⟨_, w⟩ => pure (Tensor.detach w.toFloat32, false)
    | none => do
      pure (model.embed_tokens, true)

  pure { model, lmHead, tieWordEmbeddings }

end Qwen3ForCausalLM

end Tyr.Qwen3
