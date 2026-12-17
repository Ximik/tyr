/-
  Tyr/Model/Qwen35/VLWeights.lean

  Pretrained weight loading for Qwen3.5 multimodal wrapper.
-/
import Tyr.Core.Typed.Neural
import Tyr.Lib.Checkpoint.Plan
import Tyr.Model.Qwen35.Weights
import Tyr.Model.Qwen35.Multimodal

namespace Tyr.Qwen35

variable {device : Device}

open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

private def visionNameCandidates (name : String) : Array String :=
  let out : Array String := #[name]
  let out :=
    if name.startsWith "model.visual." then
      out.push s!"visual.{name.drop 13}"
    else if name.startsWith "visual." then
      out.push s!"model.{name}"
    else
      out
  out

/-- The vision tensor `name` with shape `shape` at `dtype`. -/
private def visionPlan (name : String) (shape : Shape) (dtype : DType) [DType.Numeric dtype] :
    PlanM device (Build (Tensor ⟨shape, dtype, device⟩)) :=
  tensorOf (visionNameCandidates name) ⟨shape, dtype⟩

private def visionLayerNormPlan (base : String) (dim : Nat) :
    PlanM device (Build (Qwen35VisionLayerNorm (device := device) dim)) := do
  let w ← tensorOf (visionNameCandidates s!"{base}.weight") ⟨#[dim], .Float32⟩
  let b ← tensorOf (visionNameCandidates s!"{base}.bias") ⟨#[dim], .Float32⟩
  return return { weight := Tensor.detach (← w), bias := Tensor.detach (← b), eps := 1e-6 }

private def visionMLPPlan (cfg : VisionConfig) (layerIdx : Nat) (dtype : DType) [DType.Numeric dtype] :
    PlanM device (Build (Qwen35VisionMLP (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.visual.blocks.{layerIdx}.mlp"
  let w1 ← visionPlan s!"{p}.linear_fc1.weight" #[cfg.intermediate_size, cfg.hidden_size] dtype
  let b1 ← visionPlan s!"{p}.linear_fc1.bias" #[cfg.intermediate_size] dtype
  let w2 ← visionPlan s!"{p}.linear_fc2.weight" #[cfg.hidden_size, cfg.intermediate_size] dtype
  let b2 ← visionPlan s!"{p}.linear_fc2.bias" #[cfg.hidden_size] dtype
  return return {
    linear_fc1_weight := Tensor.detach (← w1)
    linear_fc1_bias := Tensor.detach (← b1)
    linear_fc2_weight := Tensor.detach (← w2)
    linear_fc2_bias := Tensor.detach (← b2) }

private def visionAttentionPlan (cfg : VisionConfig) (layerIdx : Nat) (dtype : DType) [DType.Numeric dtype] :
    PlanM device (Build (Qwen35VisionAttention (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.visual.blocks.{layerIdx}.attn"
  let qkvW ← visionPlan s!"{p}.qkv.weight" #[cfg.hidden_size * 3, cfg.hidden_size] dtype
  let qkvB ← visionPlan s!"{p}.qkv.bias" #[cfg.hidden_size * 3] dtype
  let projW ← visionPlan s!"{p}.proj.weight" #[cfg.hidden_size, cfg.hidden_size] dtype
  let projB ← visionPlan s!"{p}.proj.bias" #[cfg.hidden_size] dtype
  return return {
    qkv_weight := Tensor.detach (← qkvW)
    qkv_bias := Tensor.detach (← qkvB)
    proj_weight := Tensor.detach (← projW)
    proj_bias := Tensor.detach (← projB) }

private def visionBlockPlan (cfg : VisionConfig) (layerIdx : Nat) (dtype : DType) [DType.Numeric dtype] :
    PlanM device (Build (Qwen35VisionBlock (dtype := dtype) (device := device) cfg)) := do
  let norm1 ← visionLayerNormPlan s!"model.visual.blocks.{layerIdx}.norm1" cfg.hidden_size
  let norm2 ← visionLayerNormPlan s!"model.visual.blocks.{layerIdx}.norm2" cfg.hidden_size
  let attn ← visionAttentionPlan cfg layerIdx dtype
  let mlp ← visionMLPPlan cfg layerIdx dtype
  return return { norm1 := ← norm1, norm2 := ← norm2, attn := ← attn, mlp := ← mlp }

private def patchEmbedNames : Array String := visionNameCandidates "model.visual.patch_embed.proj.weight"

/-- The vision tower at `dtype`, the stored dtype of its patch embedding. -/
private def visionModelPlan (cfg : VisionConfig) (dtype : DType) [DType.Numeric dtype] :
    PlanM device (Build (Qwen35VisionModel (device := device) cfg dtype)) := do
  let convW ← tensorOf patchEmbedNames
    ⟨#[cfg.hidden_size, cfg.in_channels, cfg.temporal_patch_size.val, cfg.patch_size.val, cfg.patch_size.val], dtype⟩
  let convB ← visionPlan "model.visual.patch_embed.proj.bias" #[cfg.hidden_size] dtype
  let posEmbed ← visionPlan "model.visual.pos_embed.weight" #[cfg.num_position_embeddings, cfg.hidden_size] dtype
  let blocks ← vector fun (i : Fin cfg.depth) => visionBlockPlan cfg i dtype
  let mergedHidden := cfg.hidden_size * VisionConfig.mergeUnit cfg
  let mergerNorm ← visionLayerNormPlan "model.visual.merger.norm" cfg.hidden_size
  let fc1W ← visionPlan "model.visual.merger.linear_fc1.weight" #[mergedHidden, mergedHidden] dtype
  let fc1B ← visionPlan "model.visual.merger.linear_fc1.bias" #[mergedHidden] dtype
  let fc2W ← visionPlan "model.visual.merger.linear_fc2.weight" #[cfg.out_hidden_size, mergedHidden] dtype
  let fc2B ← visionPlan "model.visual.merger.linear_fc2.bias" #[cfg.out_hidden_size] dtype
  return do
    let patchW : Tensor { device := device, shape := #[cfg.hidden_size, VisionConfig.patchDim cfg], dtype := dtype } :=
      Tensor.reshape (← convW) #[cfg.hidden_size, VisionConfig.patchDim cfg]
    return {
      patch_embed := { weight := Tensor.detach patchW, bias := Tensor.detach (← convB) }
      pos_embed := Tensor.detach (← posEmbed)
      blocks := ← blocks
      merger := {
        norm := ← mergerNorm
        linear_fc1_weight := Tensor.detach (← fc1W)
        linear_fc1_bias := Tensor.detach (← fc1B)
        linear_fc2_weight := Tensor.detach (← fc2W)
        linear_fc2_bias := Tensor.detach (← fc2B) } }

namespace Qwen35ForConditionalGeneration

/-- The multimodal model: the text model at `dtype` and the vision tower at
`visionDType`; every weight is converted to its dtype as it is loaded. -/
def plan (cfg : VLConfig) (dtype visionDType : DType) [DType.RealFloating dtype] [DType.Numeric visionDType] :
    PlanM device (Build (Qwen35ForConditionalGeneration (device := device) cfg dtype visionDType)) := do
  let visual ← visionModelPlan cfg.vision_config visionDType
  let languageModel ← Qwen35ForCausalLM.plan cfg.text_config dtype
  return return { visual := ← visual, language_model := ← languageModel }

/-- Load Qwen3.5 multimodal model from a SafeTensors file or a directory of
shards: the text model at `dtype?`, or else the stored dtype of the embeddings,
and the vision tower at the stored dtype of its patch embedding. -/
def load (path : System.FilePath) (cfg : VLConfig := {})
    (device : Device := Device.CPU)
    (dtype? : Option RealFloatingDType := none)
    : IO (Σ dtype : RealFloatingDType, Σ visionDType : RealFloatingDType,
      Qwen35ForConditionalGeneration (device := device) cfg dtype.val visionDType.val) := do
  let src ← Source.open path
  let dtype ← Qwen35ForCausalLM.modelDType src dtype?
  let visionDType ← src.floatingDType patchEmbedNames
  let model ← execute src device (plan cfg dtype.val visionDType.val)
  pure ⟨dtype, visionDType, model⟩

end Qwen35ForConditionalGeneration

end Tyr.Qwen35
