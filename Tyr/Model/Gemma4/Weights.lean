/-
  Tyr/Model/Gemma4/Weights.lean

  Pretrained weight loading for standalone Gemma 4 text causal-LM.
  Supports:
  - single-file and sharded Hugging Face SafeTensors checkpoints
  - small-model per-layer input blocks (E2B/E4B)
  - dense and MoE feed-forward branches

  The loader is a plan (`Tyr.Lib.Checkpoint.Plan`).
-/
import Tyr.IO.Log
import Tyr.Lib.Checkpoint.Plan
import Tyr.Model.Gemma4.Model
import Tyr.Core.Util

namespace Tyr.Gemma4

variable {device : Device} {dtype : DType}

open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build Step)
open Tyr.Checkpoint.PlanM

private def tensorNameCandidates (name : String) : Array String :=
  Id.run do
    let modelPrefix := "model."
    let llmPrefix := "language_model."
    let modelLlmPrefix := "model.language_model."
    let mut out : Array String := #[]
    out := out.pushUnique name
    if name.startsWith modelLlmPrefix then
      let suffix := (name.drop modelLlmPrefix.length).toString
      out := out.pushUnique suffix
      out := out.pushUnique s!"{modelPrefix}{suffix}"
      out := out.pushUnique s!"{llmPrefix}{suffix}"
    else if name.startsWith llmPrefix then
      let suffix := (name.drop llmPrefix.length).toString
      out := out.pushUnique suffix
      out := out.pushUnique s!"{modelPrefix}{suffix}"
      out := out.pushUnique s!"{modelLlmPrefix}{suffix}"
    else if name.startsWith modelPrefix then
      let suffix := (name.drop modelPrefix.length).toString
      out := out.pushUnique suffix
      out := out.pushUnique s!"{llmPrefix}{suffix}"
      out := out.pushUnique s!"{modelLlmPrefix}{suffix}"
    else
      out := out.pushUnique s!"{modelPrefix}{name}"
      out := out.pushUnique s!"{llmPrefix}{name}"
      out := out.pushUnique s!"{modelLlmPrefix}{name}"
    out

private def parameterNameCandidates (name : String) : Array String :=
  Id.run do
    let mut out := tensorNameCandidates name
    if !name.endsWith ".weight" then
      for cand in tensorNameCandidates s!"{name}.weight" do
        out := out.pushUnique cand
    out

private def freezeStored {shape : Shape} (tensor : SomeDTypeTensor shape device) :
    SomeDTypeTensor shape device := ⟨tensor.1, tensor.2.detach⟩

/-- The parameter `name` with shape `shape` at `dtype`. -/
private def parameterPlan (name : String) (shape : Shape) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨shape, dtype, device⟩)) :=
  tensorOf (parameterNameCandidates name) ⟨shape, dtype⟩ cast

/-- The parameter `name` with shape `shape`, in its stored dtype. -/
private def parameterAnyPlan (name : String) (shape : Shape) :
    PlanM device (Build (SomeDTypeTensor shape device)) :=
  tensorAnyOf (parameterNameCandidates name) shape

/-- The RMSNorm weight `name`, of `dim` entries, in its stored dtype. -/
private def rmsNormPlan (name : String) (dim : Nat) (eps : Float) :
    PlanM device (Build (Gemma4RMSNorm (device := device) dim)) := do
  let w ← parameterAnyPlan name #[dim]
  return return Gemma4RMSNorm.fromCheckpointWeight (freezeStored (← w)) eps

/-- The tensor `name` of shape `shape` at `dtype`, detached. -/
private def weightPlan (name : String) (shape : Shape) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨shape, dtype, device⟩)) := do
  return (·.detach) <$> (← parameterPlan name shape dtype cast)

private def attentionPlan (cfg : Config) (layerIdx : Fin cfg.num_hidden_layers) (cast : Bool) :
    PlanM device (Build (Gemma4Attention (dtype := dtype) (device := device) cfg (cfg.isFull layerIdx))) := do
  let p := s!"model.language_model.layers.{layerIdx}.self_attn"
  let full := cfg.isFull layerIdx
  let q ← weightPlan s!"{p}.q_proj" #[cfg.num_attention_heads * cfg.kindHeadDim full, cfg.hidden_size] dtype cast
  let k ← weightPlan s!"{p}.k_proj" #[cfg.kindKVHeads full * cfg.kindHeadDim full, cfg.hidden_size] dtype cast
  let v ← select (cfg.kindHasValueProj full) (pure (pure ()))
    (weightPlan s!"{p}.v_proj" #[cfg.kindKVHeads full * cfg.kindHeadDim full, cfg.hidden_size] dtype cast)
  let o ← weightPlan s!"{p}.o_proj" #[cfg.hidden_size, cfg.num_attention_heads * cfg.kindHeadDim full] dtype cast
  let qNorm ← rmsNormPlan s!"{p}.q_norm" (cfg.kindHeadDim full) cfg.rms_norm_eps
  let kNorm ← rmsNormPlan s!"{p}.k_norm" (cfg.kindHeadDim full) cfg.rms_norm_eps
  return return {
    q_proj := ← q, k_proj := ← k, v_proj := ← v, o_proj := ← o
    q_norm := ← qNorm, k_norm := ← kNorm }

private def denseMLPPlan (cfg : Config) (layerIdx : Fin cfg.num_hidden_layers) (cast : Bool) :
    PlanM device (Build (Gemma4MLP (dtype := dtype) (device := device) cfg (cfg.layerIntermediateSize layerIdx))) := do
  let p := s!"model.language_model.layers.{layerIdx}.mlp"
  let width := cfg.layerIntermediateSize layerIdx
  let gate ← weightPlan s!"{p}.gate_proj" #[width, cfg.hidden_size] dtype cast
  let up ← weightPlan s!"{p}.up_proj" #[width, cfg.hidden_size] dtype cast
  let down ← weightPlan s!"{p}.down_proj" #[cfg.hidden_size, width] dtype cast
  return return { gate_proj := ← gate, up_proj := ← up, down_proj := ← down }

private def perLayerInputPlan (cfg : Config) (layerIdx : Nat) (cast : Bool) :
    PlanM device (Build (Gemma4PerLayerInputBlock (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.language_model.layers.{layerIdx}"
  let gate ← parameterPlan s!"{p}.per_layer_input_gate" #[cfg.hidden_size_per_layer_input, cfg.hidden_size] dtype cast
  let proj ← parameterPlan s!"{p}.per_layer_projection" #[cfg.hidden_size, cfg.hidden_size_per_layer_input] dtype cast
  let norm ← rmsNormPlan s!"{p}.post_per_layer_input_norm" cfg.hidden_size cfg.rms_norm_eps
  return return {
    per_layer_input_gate := (← gate).detach
    per_layer_projection := (← proj).detach
    post_per_layer_input_norm := ← norm }

private def moeBranchPlan (cfg : Config) (layerIdx : Nat) (cast : Bool) :
    PlanM device (Build (Gemma4MoeBranch (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.language_model.layers.{layerIdx}"
  let routerProj ← parameterAnyPlan s!"{p}.router.proj" #[cfg.num_experts, cfg.hidden_size]
  let routerScale ← parameterAnyPlan s!"{p}.router.scale" #[cfg.hidden_size]
  let perExpertScale ← parameterAnyPlan s!"{p}.router.per_expert_scale" #[cfg.num_experts]
  let gateUp ← parameterPlan s!"{p}.experts.gate_up_proj"
    #[cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size] dtype cast
  let down ← parameterPlan s!"{p}.experts.down_proj"
    #[cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size] dtype cast
  let post1 ← rmsNormPlan s!"{p}.post_feedforward_layernorm_1" cfg.hidden_size cfg.rms_norm_eps
  let post2 ← rmsNormPlan s!"{p}.post_feedforward_layernorm_2" cfg.hidden_size cfg.rms_norm_eps
  let pre2 ← rmsNormPlan s!"{p}.pre_feedforward_layernorm_2" cfg.hidden_size cfg.rms_norm_eps
  return return {
    router := {
      proj := (← routerProj).2.toFloat32.detach
      scale := (← routerScale).2.toFloat32.detach
      per_expert_scale := (← perExpertScale).2.toFloat32.detach }
    experts := { gate_up_proj := (← gateUp).detach, down_proj := (← down).detach }
    post_feedforward_layernorm_1 := ← post1
    post_feedforward_layernorm_2 := ← post2
    pre_feedforward_layernorm_2 := ← pre2 }

private def layerPlan (cfg : Config) (layerIdx : Fin cfg.num_hidden_layers) (cast : Bool) :
    PlanM device (Build (Gemma4Layer (dtype := dtype) (device := device) cfg layerIdx)) := do
  let p := s!"model.language_model.layers.{layerIdx}"
  let selfAttn ← attentionPlan cfg layerIdx cast
  let mlp ← denseMLPPlan cfg layerIdx cast
  let inputNorm ← rmsNormPlan s!"{p}.input_layernorm" cfg.hidden_size cfg.rms_norm_eps
  let postAttnNorm ← rmsNormPlan s!"{p}.post_attention_layernorm" cfg.hidden_size cfg.rms_norm_eps
  let preFfnNorm ← rmsNormPlan s!"{p}.pre_feedforward_layernorm" cfg.hidden_size cfg.rms_norm_eps
  let postFfnNorm ← rmsNormPlan s!"{p}.post_feedforward_layernorm" cfg.hidden_size cfg.rms_norm_eps
  let perLayerInput ← if Config.hasPerLayerInput cfg then some <$> perLayerInputPlan cfg layerIdx cast else pure none
  let moe ← select (Config.isMoE cfg) (pure (pure ())) (moeBranchPlan cfg layerIdx cast)
  let layerScalar ← parameterPlan s!"{p}.layer_scalar" #[1] dtype cast
  return return {
    self_attn := ← selfAttn
    mlp := ← mlp
    input_layernorm := ← inputNorm
    post_attention_layernorm := ← postAttnNorm
    pre_feedforward_layernorm := ← preFfnNorm
    post_feedforward_layernorm := ← postFfnNorm
    per_layer_input := ← perLayerInput.mapM id
    moe := ← moe
    layer_scalar := (← layerScalar).detach }

namespace Gemma4ForCausalLM

/-- The plan of the text model at `dtype`; with `cast`, every weight of
another dtype is converted to it as it is loaded. -/
def plan (cfg : Config) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)) := do
  let embed ← parameterPlan "model.language_model.embed_tokens" #[cfg.vocab_size, cfg.hidden_size] dtype cast
  let perLayer := Config.hasPerLayerInput cfg
  let embedPerLayer ← if perLayer then
      some <$> parameterPlan "model.language_model.embed_tokens_per_layer"
        #[cfg.vocab_size_per_layer_input, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input] dtype cast
    else pure none
  let projection ← if perLayer then
      some <$> parameterPlan "model.language_model.per_layer_model_projection"
        #[cfg.num_hidden_layers * cfg.hidden_size_per_layer_input, cfg.hidden_size] dtype cast
    else pure none
  let projectionNorm ← if perLayer then
      some <$> rmsNormPlan "model.language_model.per_layer_projection_norm"
        cfg.hidden_size_per_layer_input cfg.rms_norm_eps
    else pure none
  let layers ← dvector (α := Gemma4Layer (dtype := dtype) (device := device) cfg) fun i => layerPlan cfg i cast
  let norm ← rmsNormPlan "model.language_model.norm" cfg.hidden_size cfg.rms_norm_eps
  let lmHead ← if (← firstPresent? (parameterNameCandidates "lm_head")).isSome then
      some <$> parameterPlan "lm_head" #[cfg.vocab_size, cfg.hidden_size] dtype cast
    else
      unless cfg.tie_word_embeddings do fail (.missing (parameterNameCandidates "lm_head"))
      pure none
  return do
    let embed := (← embed).detach
    let lmHead ← match lmHead with
      | some w => pure (← w).detach
      | none => pure embed
    return {
      model := {
        embed_tokens := embed
        embed_tokens_per_layer := (← embedPerLayer.mapM id).map (·.detach)
        per_layer_model_projection := (← projection.mapM id).map (·.detach)
        per_layer_projection_norm := ← projectionNorm.mapM id
        layers := ← layers
        norm := ← norm }
      lmHead
      tieWordEmbeddings := cfg.tie_word_embeddings }

/-- The dtype the text model is loaded at: `dtype?`, or else the stored dtype
of the embeddings. -/
def modelDType (src : Source) (dtype? : Option RealFloatingDType) : IO RealFloatingDType :=
  match dtype? with
  | some dtype => pure dtype
  | none => src.floatingDType (parameterNameCandidates "model.language_model.embed_tokens")

/-- Load Gemma 4 model from a SafeTensors file or a directory of shards. The
model dtype is `dtype?`, every weight of that dtype cast to it once here, or
else the stored dtype of the embeddings, which every such weight must have. -/
def load (path : System.FilePath) (cfg : Config := Config.gemma4_E4B) (device : Device := .CPU)
    (dtype? : Option RealFloatingDType := none)
    : IO (Σ dtype : RealFloatingDType, Gemma4ForCausalLM (device := device) cfg dtype.val) := do
  let src ← Source.open path
  let dtype ← modelDType src dtype?
  let model ← Checkpoint.execute src device (plan cfg dtype.val dtype?.isSome)
  pure ⟨dtype, model⟩

end Gemma4ForCausalLM

end Tyr.Gemma4
