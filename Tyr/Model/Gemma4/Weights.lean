/-
  Tyr/Model/Gemma4/Weights.lean

  Pretrained weight loading for standalone Gemma 4 text causal-LM.
  Supports:
  - single-file and sharded Hugging Face SafeTensors checkpoints
  - small-model per-layer input blocks (E2B/E4B)
  - dense and MoE feed-forward branches

  The loader is a plan (`Tyr.IO.SafeTensors.Plan`). Weights smaller than the
  largest layer's are zero-padded to it as they are loaded.
-/
import Tyr.IO.Log
import Tyr.IO.SafeTensors.Execute
import Tyr.Model.Gemma4.Model
import Tyr.Core.Util

namespace Tyr.Gemma4

variable {device : Device} {dtype : DType}

open Tyr.SafeTensors (Source PlanM Build)
open Tyr.SafeTensors.PlanM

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

/-- `x`, of `srcDim` entries, at the start of `blank`, zeros of `dstDim`
entries in its dtype. -/
private def pad1 {srcDim dstDim : Nat} (h : srcDim ≤ dstDim) (device : Device) :
    Array RawTensor → Except String RawTensor
  | #[x, blank] =>
    let x : Tensor ⟨#[srcDim], x.dtype, device⟩ := Tensor.ofRaw! x
    let blank : Tensor ⟨#[dstDim], x.dtype, device⟩ := Tensor.ofRaw! blank
    .ok (Tensor.sliceScatter blank 0 0 x).raw
  | _ => .error "expected a tensor and zeros"

/-- `x`, of shape `[rows, cols]`, at the origin of `blank`, zeros of shape
`[dstRows, dstCols]` in its dtype; `wide` is zeros of shape `[rows, dstCols]`. -/
private def pad2 {rows cols dstRows dstCols : Nat} (h : rows ≤ dstRows ∧ cols ≤ dstCols) (device : Device) :
    Array RawTensor → Except String RawTensor
  | #[x, blank, wide] =>
    let x : Tensor ⟨#[rows, cols], x.dtype, device⟩ := Tensor.ofRaw! x
    let blank : Tensor ⟨#[dstRows, dstCols], x.dtype, device⟩ := Tensor.ofRaw! blank
    let wide : Tensor ⟨#[rows, dstCols], x.dtype, device⟩ := Tensor.ofRaw! wide
    have := h.1; have := h.2
    .ok (Tensor.sliceScatter blank 0 0 (Tensor.sliceScatter wide 1 0 x)).raw
  | _ => .error "expected a tensor and two zeros"

/-- The parameter `name` of shape `src`, turned into shape `dst` at `dtype` by
`pad`, which gets the stored tensor and then zeros of each of `blanks` in the
stored dtype. The stored dtype must be `dtype` unless `cast`. -/
private def paddedPlan (name : String) (src dst : Shape) (blanks : Array Shape)
    (pad : Array RawTensor → Except String RawTensor) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨dst, dtype, device⟩)) := do
  let names := parameterNameCandidates name
  let some stored ← firstPresent? names | fail (.missing names); return failed name
  let some spec ← stored? stored | fail (.missing #[stored]); return failed name
  custom (#[.stored { name := stored, shape := src, dtype? := if cast then none else some dtype }] ++
      blanks.map fun shape => .zeros ⟨shape, spec.dtype⟩) ⟨dst, dtype⟩
    fun xs => return RawTensor.castDType (← pad xs) dtype

/-- The parameter `name` with shape `shape` at `dtype`. -/
private def parameterPlan (name : String) (shape : Shape) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨shape, dtype, device⟩)) :=
  tensorOf (parameterNameCandidates name) ⟨shape, dtype⟩ cast

/-- The matrix `name`, stored as `[rows, cols]`, zero-padded to `[dstRows, dstCols]`, at `dtype`. -/
private def matrixPlan (name : String) {rows cols dstRows dstCols : Nat}
    (h : rows ≤ dstRows ∧ cols ≤ dstCols) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨#[dstRows, dstCols], dtype, device⟩)) :=
  paddedPlan name #[rows, cols] #[dstRows, dstCols] #[#[dstRows, dstCols], #[rows, dstCols]]
    (pad2 h device) dtype cast

/-- The parameter `name` with shape `shape`, in its stored dtype. -/
private def parameterAnyPlan (name : String) (shape : Shape) :
    PlanM device (Build (SomeDTypeTensor shape device)) :=
  tensorAnyOf (parameterNameCandidates name) shape

/-- The RMSNorm weight `name`, stored with `srcDim` entries, zero-padded to `dstDim`. -/
private def rmsNormPlan (name : String) {srcDim dstDim : Nat} (h : srcDim ≤ dstDim) (eps : Float) :
    PlanM device (Build (Gemma4RMSNorm (device := device) dstDim)) := do
  let names := parameterNameCandidates name
  let some stored ← firstPresent? names | fail (.missing names); return failed name
  let some spec ← stored? stored | fail (.missing #[stored]); return failed name
  let w ← paddedPlan (device := device) stored #[srcDim] #[dstDim] #[#[dstDim]] (pad1 h device) spec.dtype false
  return return Gemma4RMSNorm.fromCheckpointWeight (freezeStored ⟨spec.dtype, ← w⟩) eps

private def layerHeadDim (cfg : Config) (layerType : LayerType) : Nat :=
  match layerType with
  | .slidingAttention => cfg.head_dim
  | .fullAttention => Config.fullHeadDim cfg

private def layerNumKVHeads (cfg : Config) (layerType : LayerType) : Nat :=
  match layerType with
  | .slidingAttention => cfg.num_key_value_heads
  | .fullAttention => Config.fullNumKVHeads cfg

private def layerAttentionDim (cfg : Config) (layerType : LayerType) : Nat :=
  cfg.num_attention_heads * layerHeadDim cfg layerType

private def layerKVProjDim (cfg : Config) (layerType : LayerType) : Nat :=
  layerNumKVHeads cfg layerType * layerHeadDim cfg layerType

private theorem layerHeadDim_le (cfg : Config) (t : LayerType) : layerHeadDim cfg t ≤ Config.maxHeadDim cfg := by
  cases t
  · exact cfg.headDim_le_max
  · exact cfg.fullHeadDim_le_max

private theorem layerAttentionDim_le (cfg : Config) (t : LayerType) :
    layerAttentionDim cfg t ≤ Config.maxAttentionDim cfg := by
  cases t
  · exact cfg.qSliding_le
  · exact cfg.qFull_le

private theorem layerKVProjDim_le (cfg : Config) (t : LayerType) :
    layerKVProjDim cfg t ≤ Config.maxKVProjDim cfg := by
  cases t
  · exact cfg.kvSliding_le
  · exact cfg.kvFull_le

private theorem layerIntermediateSize_le (cfg : Config) (i : Nat) :
    Config.layerIntermediateSize cfg i ≤ Config.maxIntermediateSize cfg := by
  show Gemma4Config.layerIntermediateSize cfg i ≤ Gemma4Config.maxIntermediateSize cfg
  unfold Gemma4Config.layerIntermediateSize Gemma4Config.maxIntermediateSize
  cases cfg.use_double_wide_mlp <;> simp <;> split <;> omega

private def attentionPlan (cfg : Config) (layerIdx : Fin cfg.num_hidden_layers) (cast : Bool) :
    PlanM device (Build (Gemma4Attention (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.language_model.layers.{layerIdx}.self_attn"
  let layerType := Config.layerTypeAt cfg layerIdx
  let q ← matrixPlan s!"{p}.q_proj" ⟨layerAttentionDim_le cfg layerType, Nat.le_refl cfg.hidden_size⟩ dtype cast
  let k ← matrixPlan s!"{p}.k_proj" ⟨layerKVProjDim_le cfg layerType, Nat.le_refl cfg.hidden_size⟩ dtype cast
  let v ← if cfg.attention_k_eq_v && layerType == .fullAttention then
      zeros ⟨#[Config.maxKVProjDim cfg, cfg.hidden_size], dtype⟩
    else
      matrixPlan s!"{p}.v_proj" ⟨layerKVProjDim_le cfg layerType, Nat.le_refl cfg.hidden_size⟩ dtype cast
  let o ← matrixPlan s!"{p}.o_proj" ⟨Nat.le_refl cfg.hidden_size, layerAttentionDim_le cfg layerType⟩ dtype cast
  let qNorm ← rmsNormPlan s!"{p}.q_norm" (layerHeadDim_le cfg layerType) cfg.rms_norm_eps
  let kNorm ← rmsNormPlan s!"{p}.k_norm" (layerHeadDim_le cfg layerType) cfg.rms_norm_eps
  return return {
    q_proj := (← q).detach, k_proj := (← k).detach, v_proj := (← v).detach, o_proj := (← o).detach
    q_norm := ← qNorm, k_norm := ← kNorm }

private def denseMLPPlan (cfg : Config) (layerIdx : Nat) (cast : Bool) :
    PlanM device (Build (Gemma4MLP (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.language_model.layers.{layerIdx}.mlp"
  let gate ← matrixPlan s!"{p}.gate_proj" ⟨layerIntermediateSize_le cfg layerIdx, Nat.le_refl cfg.hidden_size⟩ dtype cast
  let up ← matrixPlan s!"{p}.up_proj" ⟨layerIntermediateSize_le cfg layerIdx, Nat.le_refl cfg.hidden_size⟩ dtype cast
  let down ← matrixPlan s!"{p}.down_proj" ⟨Nat.le_refl cfg.hidden_size, layerIntermediateSize_le cfg layerIdx⟩ dtype cast
  return return { gate_proj := (← gate).detach, up_proj := (← up).detach, down_proj := (← down).detach }

private def perLayerInputPlan (cfg : Config) (layerIdx : Nat) (cast : Bool) :
    PlanM device (Build (Gemma4PerLayerInputBlock (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.language_model.layers.{layerIdx}"
  let gate ← parameterPlan s!"{p}.per_layer_input_gate" #[cfg.hidden_size_per_layer_input, cfg.hidden_size] dtype cast
  let proj ← parameterPlan s!"{p}.per_layer_projection" #[cfg.hidden_size, cfg.hidden_size_per_layer_input] dtype cast
  let norm ← rmsNormPlan s!"{p}.post_per_layer_input_norm" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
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
  let post1 ← rmsNormPlan s!"{p}.post_feedforward_layernorm_1" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
  let post2 ← rmsNormPlan s!"{p}.post_feedforward_layernorm_2" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
  let pre2 ← rmsNormPlan s!"{p}.pre_feedforward_layernorm_2" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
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
    PlanM device (Build (Gemma4Layer (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.language_model.layers.{layerIdx}"
  let selfAttn ← attentionPlan cfg layerIdx cast
  let mlp ← denseMLPPlan cfg layerIdx cast
  let inputNorm ← rmsNormPlan s!"{p}.input_layernorm" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
  let postAttnNorm ← rmsNormPlan s!"{p}.post_attention_layernorm" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
  let preFfnNorm ← rmsNormPlan s!"{p}.pre_feedforward_layernorm" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
  let postFfnNorm ← rmsNormPlan s!"{p}.post_feedforward_layernorm" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
  let perLayerInput ← if Config.hasPerLayerInput cfg then some <$> perLayerInputPlan cfg layerIdx cast else pure none
  let moe ← select (Config.isMoE cfg) (pure (pure ())) (moeBranchPlan cfg layerIdx cast)
  let layerScalar ← parameterPlan s!"{p}.layer_scalar" #[1] dtype cast
  return return {
    layerIdx := layerIdx
    layerType := Config.layerTypeAt cfg layerIdx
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
        (Nat.le_refl cfg.hidden_size_per_layer_input) cfg.rms_norm_eps
    else pure none
  let layers ← (Vector.ofFnM (n := cfg.num_hidden_layers) fun i => layerPlan (dtype := dtype) cfg i cast)
  let norm ← rmsNormPlan "model.language_model.norm" (Nat.le_refl cfg.hidden_size) cfg.rms_norm_eps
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
        layers := ← layers.mapM id
        norm := ← norm }
      lmHead
      tieWordEmbeddings := cfg.tie_word_embeddings }

/-- Load Gemma 4 model from a SafeTensors file or a directory of shards. The
model dtype is `dtype?`, every weight of that dtype cast to it once here, or
else the stored dtype of the embeddings, which every such weight must have. -/
def load (path : String) (cfg : Config := Config.gemma4_E4B) (device : Device := .CPU)
    (dtype? : Option RealFloatingDType := none)
    : IO (Σ dtype : RealFloatingDType, Gemma4ForCausalLM (device := device) cfg dtype.val) := do
  let src ← Source.open path
  let dtype ← match dtype? with
    | some dtype => pure dtype
    | none => do
      let embedNames := parameterNameCandidates "model.language_model.embed_tokens"
      let some name := src.find? embedNames
        | throw <| IO.userError s!"{path}: none of {embedNames}"
      let some spec := src.spec? name | throw <| IO.userError s!"{path}: no stored spec for {name}"
      let floating ← IO.ofExcept spec.dtype.realFloating?
      pure ⟨spec.dtype, floating.down.valid⟩
  let model ← SafeTensors.execute src device (plan cfg dtype.val dtype?.isSome)
  pure ⟨dtype, model⟩

end Gemma4ForCausalLM

end Tyr.Gemma4
