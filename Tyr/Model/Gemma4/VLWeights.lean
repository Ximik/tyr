/-
  Tyr/Model/Gemma4/VLWeights.lean

  Pretrained weight loading for the Gemma 4 multimodal wrapper.
-/
import Tyr.Lib.Checkpoint.Plan
import Tyr.Model.Gemma4.Weights
import Tyr.Model.Gemma4.Multimodal
import Tyr.Core.Util

namespace Tyr.Gemma4

variable {device : Device} {dtype : DType}

open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

private def freezeStored {shape : Shape} (tensor : SomeDTypeTensor shape device) :
    SomeDTypeTensor shape device := ⟨tensor.1, tensor.2.detach⟩

private def visionTensorNameCandidates (name : String) : Array String :=
  Id.run do
    let mut out : Array String := #[]
    out := out.pushUnique name
    if name.startsWith "model." then
      out := out.pushUnique (name.drop 6).toString
    else
      out := out.pushUnique s!"model.{name}"
    out

private def visionParameterNameCandidates (name : String) : Array String :=
  Id.run do
    let mut out := visionTensorNameCandidates name
    if !name.endsWith ".weight" then
      for suffix in [".weight", ".linear.weight"] do
        for cand in visionTensorNameCandidates s!"{name}{suffix}" do
          out := out.pushUnique cand
    out

/-- The scalar `name` as a `Float`, if the checkpoint has it. -/
private def scalarPlan (name : String) : PlanM device (Build (Option Float)) := do
  match ← tensorAnyOf? (device := device) (visionTensorNameCandidates name) #[] with
  | some t => return return (Tensor.toFloatArray (← t).2)[0]?
  | none => return pure none

private def visionLinearPlan (name : String) (outDim inDim : Nat) (dtype : DType) :
    PlanM device (Build (Gemma4VisionLinear (device := device) outDim inDim dtype)) := do
  let w ← tensorOf (visionParameterNameCandidates name) ⟨#[outDim, inDim], dtype⟩
  let inputMin ← scalarPlan s!"{name}.input_min"
  let inputMax ← scalarPlan s!"{name}.input_max"
  let outputMin ← scalarPlan s!"{name}.output_min"
  let outputMax ← scalarPlan s!"{name}.output_max"
  return return {
    weight := Tensor.detach (← w)
    input_min := ← inputMin
    input_max := ← inputMax
    output_min := ← outputMin
    output_max := ← outputMax }

private def visionRMSNormPlan (name : String) (dim : Nat) (eps : Float) :
    PlanM device (Build (Gemma4RMSNorm (device := device) dim)) := do
  let w ← tensorAnyOf (visionParameterNameCandidates name) #[dim]
  return return Gemma4RMSNorm.fromCheckpointWeight (freezeStored (← w)) eps

private def visionAttentionPlan (cfg : VisionConfig) (layerIdx : Nat) :
    PlanM device (Build (Gemma4VisionAttention (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.vision_tower.encoder.layers.{layerIdx}.self_attn"
  let q ← visionLinearPlan s!"{p}.q_proj" cfg.hidden_size cfg.hidden_size dtype
  let k ← visionLinearPlan s!"{p}.k_proj" cfg.hidden_size cfg.hidden_size dtype
  let v ← visionLinearPlan s!"{p}.v_proj" cfg.hidden_size cfg.hidden_size dtype
  let o ← visionLinearPlan s!"{p}.o_proj" cfg.hidden_size cfg.hidden_size dtype
  let qNorm ← visionRMSNormPlan s!"{p}.q_norm" cfg.head_dim cfg.rms_norm_eps
  let kNorm ← visionRMSNormPlan s!"{p}.k_norm" cfg.head_dim cfg.rms_norm_eps
  return return {
    q_proj := ← q, k_proj := ← k, v_proj := ← v, o_proj := ← o
    q_norm := ← qNorm, k_norm := ← kNorm }

private def visionMLPPlan (cfg : VisionConfig) (layerIdx : Nat) :
    PlanM device (Build (Gemma4VisionMLP (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.vision_tower.encoder.layers.{layerIdx}.mlp"
  let gate ← visionLinearPlan s!"{p}.gate_proj" cfg.intermediate_size cfg.hidden_size dtype
  let up ← visionLinearPlan s!"{p}.up_proj" cfg.intermediate_size cfg.hidden_size dtype
  let down ← visionLinearPlan s!"{p}.down_proj" cfg.hidden_size cfg.intermediate_size dtype
  return return { gate_proj := ← gate, up_proj := ← up, down_proj := ← down }

private def visionBlockPlan (cfg : VisionConfig) (layerIdx : Nat) :
    PlanM device (Build (Gemma4VisionBlock (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.vision_tower.encoder.layers.{layerIdx}"
  let inputNorm ← visionRMSNormPlan s!"{p}.input_layernorm" cfg.hidden_size cfg.rms_norm_eps
  let postAttention ← visionRMSNormPlan s!"{p}.post_attention_layernorm" cfg.hidden_size cfg.rms_norm_eps
  let preFeedforward ← visionRMSNormPlan s!"{p}.pre_feedforward_layernorm" cfg.hidden_size cfg.rms_norm_eps
  let postFeedforward ← visionRMSNormPlan s!"{p}.post_feedforward_layernorm" cfg.hidden_size cfg.rms_norm_eps
  let attention ← visionAttentionPlan (dtype := dtype) cfg layerIdx
  let mlp ← visionMLPPlan (dtype := dtype) cfg layerIdx
  return return {
    input_layernorm := ← inputNorm
    post_attention_layernorm := ← postAttention
    pre_feedforward_layernorm := ← preFeedforward
    post_feedforward_layernorm := ← postFeedforward
    self_attn := ← attention
    mlp := ← mlp }

private def patchEmbedderNames : Array String :=
  visionParameterNameCandidates "model.vision_tower.patch_embedder.input_proj"

private def projectorNames : Array String :=
  visionParameterNameCandidates "model.embed_vision.embedding_projection"

/-- The vision tower at `dtype`, the stored dtype of its linear weights. -/
private def visionModelPlan (cfg : VLConfig) (dtype : DType) :
    PlanM device (Build (Gemma4VisionModel (device := device) cfg dtype)) := do
  let inputProj ← visionLinearPlan "model.vision_tower.patch_embedder.input_proj"
    cfg.vision_config.hidden_size (VisionConfig.patchDim cfg.vision_config) dtype
  let posEmbed ← tensorOf (visionTensorNameCandidates "model.vision_tower.patch_embedder.position_embedding_table")
    ⟨#[2, cfg.vision_config.position_embedding_size, cfg.vision_config.hidden_size], .Float32⟩ (cast := true)
  let blocks ← vector fun (i : Fin cfg.vision_config.num_hidden_layers) =>
    visionBlockPlan (dtype := dtype) cfg.vision_config i
  let stdBias ← tensorOf? (visionParameterNameCandidates "model.vision_tower.std_bias")
    ⟨#[cfg.vision_config.hidden_size], .Float32⟩ (cast := true)
  let stdScale ← tensorOf? (visionParameterNameCandidates "model.vision_tower.std_scale")
    ⟨#[cfg.vision_config.hidden_size], .Float32⟩ (cast := true)
  return return {
    patch_embedder := { input_proj := ← inputProj, position_embedding_table := Tensor.detach (← posEmbed) }
    blocks := ← blocks
    std_bias := (← stdBias.mapM id).map Tensor.detach
    std_scale := (← stdScale.mapM id).map Tensor.detach }

namespace Gemma4ForConditionalGeneration

/-- The multimodal model: the text model at `textDType` (weights cast to it
when `cast`), the vision tower and the projector at their stored dtypes. -/
def plan (cfg : VLConfig) (textDType visionDType projectorDType : DType) (cast : Bool) :
    PlanM device (Build (Gemma4ForConditionalGeneration (device := device) cfg textDType visionDType projectorDType)) := do
  let visionTower ← visionModelPlan cfg visionDType
  let projection ← tensorOf projectorNames
    ⟨#[cfg.text_config.hidden_size, cfg.vision_config.hidden_size], projectorDType⟩
  let languageModel ← Gemma4ForCausalLM.plan cfg.text_config textDType cast
  return return {
    vision_tower := ← visionTower
    embed_vision := { embedding_projection := Tensor.detach (← projection) }
    language_model := ← languageModel }

/-- Load Gemma 4 multimodal model from a SafeTensors file or a directory of shards. -/
def load (path : System.FilePath) (cfg : VLConfig := {}) (device : Device := .CPU)
    (textDType? : Option RealFloatingDType := none)
    : IO (Σ textDType : RealFloatingDType, Σ visionDType : RealFloatingDType, Σ projectorDType : RealFloatingDType,
      Gemma4ForConditionalGeneration (device := device) cfg textDType.val visionDType.val projectorDType.val) := do
  let src ← Source.open path
  let textDType ← Gemma4ForCausalLM.modelDType src textDType?
  let visionDType ← src.floatingDType patchEmbedderNames
  let projectorDType ← src.floatingDType projectorNames
  let model ← execute src device (plan cfg textDType.val visionDType.val projectorDType.val textDType?.isSome)
  pure ⟨textDType, visionDType, projectorDType, model⟩

end Gemma4ForConditionalGeneration

end Tyr.Gemma4
