/-
  Tyr/Model/Qwen25Omni/Weights.lean

  Thinker text weight loading for Qwen2.5-Omni checkpoints.
  Supports both single-file and sharded SafeTensors layouts.
-/
import Tyr.Core.Typed
import Tyr.IO.SafeTensors.Execute
import Tyr.IO.SafeTensors.FP8
import Tyr.Model.Qwen25Omni.Config
import Tyr.Model.Qwen3.Model
import Tyr.Model.Qwen.Model
import Tyr.Core.Util
open Tyr.Attention Tyr.Module

namespace Tyr.Qwen25Omni

variable {device : Device}
open Tyr.SafeTensors (Source PlanM Build execute)
open Tyr.SafeTensors.PlanM

private def nameCandidates (name : String) : Array String :=
  let out : Array String := #[]
  let out := out.pushUnique name
  let out := out.pushUnique s!"thinker.{name}"
  let out := out.pushUnique s!"language_model.{name}"
  let out := out.pushUnique s!"model.language_model.{name}"
  if name.startsWith "model." then
    let suffix := (name.drop 6).toString
    let out := out.pushUnique suffix
    let out := out.pushUnique s!"thinker.{suffix}"
    let out := out.pushUnique s!"language_model.{suffix}"
    out.pushUnique s!"model.language_model.{suffix}"
  else
    out

/-- The first of `names` in Float32, whatever dtype it is stored in. -/
private def float32Plan (names : Array String) (shape : Shape) :
    PlanM device (Build (Tensor { device := device, shape := shape, dtype := .Float32 })) :=
  tensorOf names ⟨shape, .Float32⟩ (cast := true)

private def linearWeightPlan (baseName : String) (outDim inDim : Nat) :
    PlanM device (Build (Tensor { device := device, shape := #[outDim, inDim], dtype := .Float32 })) := do
  let bases := nameCandidates baseName
  let some b ← bases.findM? fun b => present s!"{b}.weight"
    | abort (.missing (bases.map (· ++ ".weight")))
  linearOrFP8 s!"{b}.weight" s!"{b}.weight_scale_inv" outDim inDim .Float32 (cast := true)

private def attentionPlan (layerIdx : Nat) (hidden_size num_heads num_kv_heads head_dim : Nat) :
    PlanM device (Build (GroupedQueryAttention (device := device) hidden_size num_heads num_kv_heads head_dim)) := do
  let p := s!"model.layers.{layerIdx}.self_attn"
  let qProj ← linearWeightPlan s!"{p}.q_proj" (num_heads * head_dim) hidden_size
  let kProj ← linearWeightPlan s!"{p}.k_proj" (num_kv_heads * head_dim) hidden_size
  let vProj ← linearWeightPlan s!"{p}.v_proj" (num_kv_heads * head_dim) hidden_size
  let oProj ← linearWeightPlan s!"{p}.o_proj" hidden_size (num_heads * head_dim)
  let qNorm ← tensorOf? (nameCandidates s!"{p}.q_norm.weight") ⟨#[head_dim], .Float32⟩ (cast := true)
  let kNorm ← tensorOf? (nameCandidates s!"{p}.k_norm.weight") ⟨#[head_dim], .Float32⟩ (cast := true)
  let qBias ← float32Plan (nameCandidates s!"{p}.q_proj.bias") #[num_heads * head_dim]
  let kBias ← float32Plan (nameCandidates s!"{p}.k_proj.bias") #[num_kv_heads * head_dim]
  let vBias ← float32Plan (nameCandidates s!"{p}.v_proj.bias") #[num_kv_heads * head_dim]
  return do
    let qNorm ← qNorm.mapM id
    let kNorm ← kNorm.mapM id
    return {
      q_proj := Tensor.detach (← qProj)
      k_proj := Tensor.detach (← kProj)
      v_proj := Tensor.detach (← vProj)
      o_proj := Tensor.detach (← oProj)
      q_norm := qNorm.map Tensor.detach
      k_norm := kNorm.map Tensor.detach
      q_bias := some (Tensor.detach (← qBias))
      k_bias := some (Tensor.detach (← kBias))
      v_bias := some (Tensor.detach (← vBias)) }

private def mlpPlan (layerIdx : Nat) (hidden_size intermediate_size : Nat) :
    PlanM device (Build (Qwen.QwenMLP (device := device) hidden_size intermediate_size)) := do
  let p := s!"model.layers.{layerIdx}.mlp"
  let gate ← linearWeightPlan s!"{p}.gate_proj" intermediate_size hidden_size
  let up ← linearWeightPlan s!"{p}.up_proj" intermediate_size hidden_size
  let down ← linearWeightPlan s!"{p}.down_proj" hidden_size intermediate_size
  return return {
    gate_proj := Tensor.detach (← gate)
    up_proj := Tensor.detach (← up)
    down_proj := Tensor.detach (← down) }

private def rmsNormPlan (name : String) (dim : Nat) : PlanM device (Build (RMSNorm (device := device) dim)) := do
  let w ← float32Plan (nameCandidates s!"{name}.weight") #[dim]
  return return { weight := Tensor.detach (← w), eps := ⟨1e-6⟩ }

private def layerPlan (layerIdx : Nat) (cfg : Config) :
    PlanM device (Build (Qwen.QwenLayer (device := device) cfg.hidden_size cfg.num_attention_heads cfg.num_key_value_heads cfg.head_dim cfg.intermediate_size)) := do
  let p := s!"model.layers.{layerIdx}"
  let inputNorm ← rmsNormPlan s!"{p}.input_layernorm" cfg.hidden_size
  let selfAttn ← attentionPlan layerIdx cfg.hidden_size cfg.num_attention_heads cfg.num_key_value_heads cfg.head_dim
  let postNorm ← rmsNormPlan s!"{p}.post_attention_layernorm" cfg.hidden_size
  let mlp ← mlpPlan layerIdx cfg.hidden_size cfg.intermediate_size
  return return {
    input_layernorm := ← inputNorm
    self_attn := ← selfAttn
    post_attention_layernorm := ← postNorm
    mlp := ← mlp }

private def thinkerModelPlan (cfg : Config) : PlanM device (Build (Qwen.Qwen3Model (device := device) cfg)) := do
  let embed ← float32Plan (nameCandidates "model.embed_tokens.weight") #[cfg.vocab_size, cfg.hidden_size]
  let layers ← vector fun (i : Fin cfg.num_hidden_layers) => layerPlan i cfg
  let norm ← rmsNormPlan "model.norm" cfg.hidden_size
  return return { embed_tokens := Tensor.detach (← embed), layers := ← layers, norm := ← norm }

/-- Qwen2.5-Omni thinker text model (causal LM). -/
abbrev Qwen25OmniForCausalLM := Qwen3.Qwen3ForCausalLM (device := device)

namespace Qwen25OmniForCausalLM

private def lmHeadCandidates : Array String := #[
  "thinker.lm_head.weight",
  "lm_head.weight",
  "model.lm_head.weight"
]

/-- The Qwen2.5-Omni thinker text model. Its head is the token embedding
when the checkpoint has no `lm_head.weight`. -/
def plan (cfg : Config := Config.qwen25omni_3B) :
    PlanM device (Build (Qwen25OmniForCausalLM (device := device) cfg)) := do
  let model ← thinkerModelPlan cfg
  let head? ← tensorOf? lmHeadCandidates ⟨#[cfg.vocab_size, cfg.hidden_size], .Float32⟩ (cast := true)
  return do
    let model ← model
    match head? with
    | some head => return { model, lmHead := Tensor.detach (← head), tieWordEmbeddings := false }
    | none => return { model, lmHead := Tensor.detach model.embed_tokens, tieWordEmbeddings := true }

/-- Load Qwen2.5-Omni thinker text model from a SafeTensors file or a
    directory of shards. -/
def load (path : System.FilePath) (cfg : Config := Config.qwen25omni_3B)
    (device : Device := .CPU) : IO (Qwen25OmniForCausalLM (device := device) cfg) := do
  execute (← Source.open path) device (plan cfg)

end Qwen25OmniForCausalLM

end Tyr.Qwen25Omni
