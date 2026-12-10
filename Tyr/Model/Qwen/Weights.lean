/-
  Tyr/Model/Qwen/Weights.lean

  Weight loading for Qwen3-4B from SafeTensors format.
  Maps HuggingFace weight names to Tyr structure.
  Supports both single-file and sharded HuggingFace models.

  Each load retains the stored dtype in a dependent package. The caller
  explicitly converts its tensor to the Float32 structure fields. FP8 weights
  and block scales keep independent dtype indices until the existing Float32
  dequantization step.
-/
import Tyr.Core.Typed
import Tyr.IO.SafeTensors.Execute
import Tyr.IO.SafeTensors.FP8
import Tyr.Model.Qwen.Config
import Tyr.Model.Qwen.Model
import Tyr.Model.Qwen.Embedder
open Tyr.Attention Tyr.Module

namespace Tyr.Qwen

variable {device : Device}
open Tyr.SafeTensors (Source PlanM Build execute)
open Tyr.SafeTensors.PlanM

/-- The tensor `name` in Float32, whatever dtype it is stored in. -/
private def float32Plan (name : String) (shape : Shape) :
    PlanM device (Build (Tensor { device := device, shape := shape, dtype := .Float32 })) :=
  tensorOf #[name] ⟨shape, .Float32⟩ (cast := true)

/-- The linear weight `<name>.weight` in Float32: dequantized when the
checkpoint has `<name>.weight_scale_inv`, cast from its stored dtype otherwise. -/
private def linearWeightPlan (name : String) (outDim inDim : Nat) :
    PlanM device (Build (Tensor { device := device, shape := #[outDim, inDim], dtype := .Float32 })) :=
  linearOrFP8 s!"{name}.weight" s!"{name}.weight_scale_inv" outDim inDim .Float32 (cast := true)

/-- One attention layer. With `loadQKNorms`, the per-head Q/K norm weights
are required. -/
def attentionPlan (layerIdx : Nat) (hidden_size num_heads num_kv_heads head_dim : Nat)
    (loadQKNorms : Bool := false) :
    PlanM device (Build (GroupedQueryAttention (device := device) hidden_size num_heads num_kv_heads head_dim)) := do
  let layerPrefix := s!"model.layers.{layerIdx}.self_attn"
  let q_proj ← linearWeightPlan s!"{layerPrefix}.q_proj" (num_heads * head_dim) hidden_size
  let k_proj ← linearWeightPlan s!"{layerPrefix}.k_proj" (num_kv_heads * head_dim) hidden_size
  let v_proj ← linearWeightPlan s!"{layerPrefix}.v_proj" (num_kv_heads * head_dim) hidden_size
  let o_proj ← linearWeightPlan s!"{layerPrefix}.o_proj" hidden_size (num_heads * head_dim)
  let norm (name : String) : PlanM device (Option (Build (Tensor { device := device, shape := #[head_dim], dtype := .Float32 }))) :=
    if loadQKNorms then some <$> float32Plan s!"{layerPrefix}.{name}.weight" #[head_dim] else pure none
  let q_norm ← norm "q_norm"
  let k_norm ← norm "k_norm"
  return do
    let q_norm ← q_norm.mapM id
    let k_norm ← k_norm.mapM id
    return {
      q_proj := Tensor.detach (← q_proj)
      k_proj := Tensor.detach (← k_proj)
      v_proj := Tensor.detach (← v_proj)
      o_proj := Tensor.detach (← o_proj)
      q_norm := q_norm.map Tensor.detach
      k_norm := k_norm.map Tensor.detach }

def mlpPlan (layerIdx : Nat) (hidden_size intermediate_size : Nat) :
    PlanM device (Build (QwenMLP (device := device) hidden_size intermediate_size)) := do
  let layerPrefix := s!"model.layers.{layerIdx}.mlp"
  let gate_proj ← linearWeightPlan s!"{layerPrefix}.gate_proj" intermediate_size hidden_size
  let up_proj ← linearWeightPlan s!"{layerPrefix}.up_proj" intermediate_size hidden_size
  let down_proj ← linearWeightPlan s!"{layerPrefix}.down_proj" hidden_size intermediate_size
  return return {
    gate_proj := Tensor.detach (← gate_proj)
    up_proj := Tensor.detach (← up_proj)
    down_proj := Tensor.detach (← down_proj) }

def rmsNormPlan (name : String) (dim : Nat) : PlanM device (Build (RMSNorm (device := device) dim)) := do
  let scale ← float32Plan s!"{name}.weight" #[dim]
  return return { weight := Tensor.detach (← scale), eps := ⟨1e-6⟩ }

def layerPlan (layerIdx : Nat) (cfg : QwenConfig) (loadQKNorms : Bool := false) :
    PlanM device (Build (QwenLayer (device := device) cfg.hidden_size cfg.num_attention_heads cfg.num_key_value_heads cfg.head_dim cfg.intermediate_size)) := do
  let layerPrefix := s!"model.layers.{layerIdx}"
  let input_layernorm ← rmsNormPlan s!"{layerPrefix}.input_layernorm" cfg.hidden_size
  let self_attn ← attentionPlan layerIdx cfg.hidden_size cfg.num_attention_heads cfg.num_key_value_heads cfg.head_dim loadQKNorms
  let post_attention_layernorm ← rmsNormPlan s!"{layerPrefix}.post_attention_layernorm" cfg.hidden_size
  let mlp ← mlpPlan layerIdx cfg.hidden_size cfg.intermediate_size
  return return {
    input_layernorm := ← input_layernorm, self_attn := ← self_attn
    post_attention_layernorm := ← post_attention_layernorm, mlp := ← mlp }

/-- The Qwen3 backbone: token embeddings, layers and the final norm. -/
def qwen3ModelPlan (cfg : QwenConfig := QwenConfig.qwen3_4B) (loadQKNorms : Bool := false) :
    PlanM device (Build (Qwen3Model (device := device) cfg)) := do
  let embed_tokens ← float32Plan "model.embed_tokens.weight" #[cfg.vocab_size, cfg.hidden_size]
  let layers ← vector fun (i : Fin cfg.num_hidden_layers) => layerPlan i cfg loadQKNorms
  let norm ← rmsNormPlan "model.norm" cfg.hidden_size
  return return { embed_tokens := Tensor.detach (← embed_tokens), layers := ← layers, norm := ← norm }

/-- Load a Qwen model as the Flux text embedder from a SafeTensors file or a
    directory of shards. -/
def loadQwenFluxEmbedder (path : System.FilePath) (cfg : QwenConfig)
    (max_seq : Nat := 512)
    (outputLayers : Array Nat := #[8, 17, 26])  -- Flux2 reference uses [9,18,27] with embedding state
    (device : Device := .CPU) : IO (QwenFluxEmbedder (device := device) cfg max_seq) := do
  -- Flux Klein text encoder has Q/K norms
  let model ← execute (← Source.open path) device (qwen3ModelPlan cfg true)
  QwenFluxEmbedder.fromModel cfg max_seq model outputLayers

end Tyr.Qwen
