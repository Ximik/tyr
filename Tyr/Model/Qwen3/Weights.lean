/-
  Tyr/Model/Qwen3/Weights.lean

  Pretrained weight loading for standalone Qwen3 causal-LM.
-/
import Tyr.Core.Typed
import Tyr.Lib.Checkpoint.Plan
import Tyr.Model.Qwen.Weights
import Tyr.Model.Qwen3.Model

namespace Tyr.Qwen3

variable {device : Device}
open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

namespace Qwen3ForCausalLM

/-- The Qwen3 causal-LM. Its head is the token embedding when the checkpoint
has no `lm_head.weight`. -/
def plan (cfg : Config := Config.qwen3_4B) : PlanM device (Build (Qwen3ForCausalLM (device := device) cfg)) := do
  let model ← Qwen.qwen3ModelPlan cfg true
  let head? ← tensorOf? #["lm_head.weight"] ⟨#[cfg.vocab_size, cfg.hidden_size], .Float32⟩ (cast := true)
  return do
    let model ← model
    match head? with
    | some head => return { model, lmHead := Tensor.detach (← head), tieWordEmbeddings := false }
    | none => return { model, lmHead := model.embed_tokens, tieWordEmbeddings := true }

/-- Load Qwen3 causal-LM from a SafeTensors file or a directory of shards. -/
def load (path : System.FilePath) (cfg : Config := Config.qwen3_4B)
    (device : Device := .CPU) : IO (Qwen3ForCausalLM (device := device) cfg) := do
  execute (← Source.open path) device (plan cfg)

end Qwen3ForCausalLM

end Tyr.Qwen3
