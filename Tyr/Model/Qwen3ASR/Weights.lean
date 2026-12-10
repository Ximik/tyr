/-
  Tyr/Model/Qwen3ASR/Weights.lean

  Pretrained weight loading for Lean Qwen3-ASR port.
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.TensorStruct
import Tyr.IO.SafeTensors.Execute
import Tyr.Lib.Module.RMSNorm
import Tyr.Model.Qwen3ASR.Model
open Tyr.Attention Tyr.Module

namespace Tyr.Qwen3ASR

variable {device : Device}

open Tyr.SafeTensors (Source PlanM Build execute)
open Tyr.SafeTensors.PlanM

/-- The weight `name` at the model dtype: its stored dtype must be `dtype`
unless `cast`, which converts it once as it is loaded. -/
private def weightPlan (dtype : DType) (cast : Bool) (name : String) (shape : Shape) :
    PlanM device (Build (Tensor { shape, dtype := dtype, device })) :=
  tensorOf #[name] ⟨shape, dtype⟩ cast

private def layerNormPlan (name : String) (dim : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (LayerNorm (device := device) dim dtype)) := do
  let w ← weightPlan dtype cast s!"{name}.weight" #[dim]
  let b ← weightPlan dtype cast s!"{name}.bias" #[dim]
  return return { weight := Tensor.detach (← w), bias := Tensor.detach (← b), eps := ⟨1e-5⟩ }

private def audioAttentionPlan (namePrefix : String) (cfg : AudioEncoderConfig) (dtype : DType) (cast : Bool) :
    PlanM device (Build (AudioAttention (device := device) (dtype := dtype) cfg)) := do
  let projDim := cfg.encoderAttentionHeads * AudioEncoderConfig.headDim cfg
  let qProjWeight ← weightPlan dtype cast s!"{namePrefix}.q_proj.weight" #[projDim, cfg.dModel]
  let qProjBias ← weightPlan dtype cast s!"{namePrefix}.q_proj.bias" #[projDim]
  let kProjWeight ← weightPlan dtype cast s!"{namePrefix}.k_proj.weight" #[projDim, cfg.dModel]
  let kProjBias ← weightPlan dtype cast s!"{namePrefix}.k_proj.bias" #[projDim]
  let vProjWeight ← weightPlan dtype cast s!"{namePrefix}.v_proj.weight" #[projDim, cfg.dModel]
  let vProjBias ← weightPlan dtype cast s!"{namePrefix}.v_proj.bias" #[projDim]
  let outProjWeight ← weightPlan dtype cast s!"{namePrefix}.out_proj.weight" #[cfg.dModel, projDim]
  let outProjBias ← weightPlan dtype cast s!"{namePrefix}.out_proj.bias" #[cfg.dModel]
  return return {
    qProjWeight := Tensor.detach (← qProjWeight)
    qProjBias := Tensor.detach (← qProjBias)
    kProjWeight := Tensor.detach (← kProjWeight)
    kProjBias := Tensor.detach (← kProjBias)
    vProjWeight := Tensor.detach (← vProjWeight)
    vProjBias := Tensor.detach (← vProjBias)
    outProjWeight := Tensor.detach (← outProjWeight)
    outProjBias := Tensor.detach (← outProjBias) }

private def audioLayerPlan (layerIdx : Nat) (cfg : AudioEncoderConfig) (dtype : DType) (cast : Bool) :
    PlanM device (Build (AudioEncoderLayer (device := device) (dtype := dtype) cfg)) := do
  let p := s!"thinker.audio_tower.layers.{layerIdx}"
  let selfAttn ← audioAttentionPlan s!"{p}.self_attn" cfg dtype cast
  let selfAttnLayerNorm ← layerNormPlan s!"{p}.self_attn_layer_norm" cfg.dModel dtype cast
  let fc1Weight ← weightPlan dtype cast s!"{p}.fc1.weight" #[cfg.encoderFfnDim, cfg.dModel]
  let fc1Bias ← weightPlan dtype cast s!"{p}.fc1.bias" #[cfg.encoderFfnDim]
  let fc2Weight ← weightPlan dtype cast s!"{p}.fc2.weight" #[cfg.dModel, cfg.encoderFfnDim]
  let fc2Bias ← weightPlan dtype cast s!"{p}.fc2.bias" #[cfg.dModel]
  let finalLayerNorm ← layerNormPlan s!"{p}.final_layer_norm" cfg.dModel dtype cast
  return return {
    selfAttn := ← selfAttn
    selfAttnLayerNorm := ← selfAttnLayerNorm
    fc1Weight := Tensor.detach (← fc1Weight)
    fc1Bias := Tensor.detach (← fc1Bias)
    fc2Weight := Tensor.detach (← fc2Weight)
    fc2Bias := Tensor.detach (← fc2Bias)
    finalLayerNorm := ← finalLayerNorm }

private def audioEncoderPlan (cfg : AudioEncoderConfig) (dtype : DType) (cast : Bool) :
    PlanM device (Build (AudioEncoder (device := device) (dtype := dtype) cfg)) := do
  let t := "thinker.audio_tower"
  let conv2d1Weight ← weightPlan dtype cast s!"{t}.conv2d1.weight" #[cfg.downsampleHiddenSize, 1, 3, 3]
  let conv2d1Bias ← weightPlan dtype cast s!"{t}.conv2d1.bias" #[cfg.downsampleHiddenSize]
  let conv2d2Weight ← weightPlan dtype cast s!"{t}.conv2d2.weight"
    #[cfg.downsampleHiddenSize, cfg.downsampleHiddenSize, 3, 3]
  let conv2d2Bias ← weightPlan dtype cast s!"{t}.conv2d2.bias" #[cfg.downsampleHiddenSize]
  let conv2d3Weight ← weightPlan dtype cast s!"{t}.conv2d3.weight"
    #[cfg.downsampleHiddenSize, cfg.downsampleHiddenSize, 3, 3]
  let conv2d3Bias ← weightPlan dtype cast s!"{t}.conv2d3.bias" #[cfg.downsampleHiddenSize]
  let convOutWeight ← weightPlan dtype cast s!"{t}.conv_out.weight" #[cfg.dModel, AudioEncoderConfig.convOutInDim cfg]
  let layers ← vector fun (i : Fin cfg.encoderLayers) => audioLayerPlan i cfg dtype cast
  let lnPost ← layerNormPlan s!"{t}.ln_post" cfg.dModel dtype cast
  let proj1Weight ← weightPlan dtype cast s!"{t}.proj1.weight" #[cfg.dModel, cfg.dModel]
  let proj1Bias ← weightPlan dtype cast s!"{t}.proj1.bias" #[cfg.dModel]
  let proj2Weight ← weightPlan dtype cast s!"{t}.proj2.weight" #[cfg.outputDim, cfg.dModel]
  let proj2Bias ← weightPlan dtype cast s!"{t}.proj2.bias" #[cfg.outputDim]
  return return {
    conv2d1Weight := Tensor.detach (← conv2d1Weight)
    conv2d1Bias := Tensor.detach (← conv2d1Bias)
    conv2d2Weight := Tensor.detach (← conv2d2Weight)
    conv2d2Bias := Tensor.detach (← conv2d2Bias)
    conv2d3Weight := Tensor.detach (← conv2d3Weight)
    conv2d3Bias := Tensor.detach (← conv2d3Bias)
    convOutWeight := Tensor.detach (← convOutWeight)
    layers := ← layers
    lnPost := ← lnPost
    proj1Weight := Tensor.detach (← proj1Weight)
    proj1Bias := Tensor.detach (← proj1Bias)
    proj2Weight := Tensor.detach (← proj2Weight)
    proj2Bias := Tensor.detach (← proj2Bias) }

private def rmsNormPlan (name : String) (dim : Nat) (eps : Float) (dtype : DType) (cast : Bool) :
    PlanM device (Build (RMSNorm (device := device) dim dtype)) := do
  let w ← weightPlan dtype cast s!"{name}.weight" #[dim]
  return return { weight := Tensor.detach (← w), eps := ⟨eps⟩ }

private def qwenAttentionPlan (namePrefix : String) (hiddenSize numHeads numKVHeads headDim : Nat)
    (dtype : DType) (cast : Bool) :
    PlanM device (Build (GroupedQueryAttention (device := device) hiddenSize numHeads numKVHeads headDim dtype)) := do
  let qProj ← weightPlan dtype cast s!"{namePrefix}.q_proj.weight" #[numHeads * headDim, hiddenSize]
  let kProj ← weightPlan dtype cast s!"{namePrefix}.k_proj.weight" #[numKVHeads * headDim, hiddenSize]
  let vProj ← weightPlan dtype cast s!"{namePrefix}.v_proj.weight" #[numKVHeads * headDim, hiddenSize]
  let oProj ← weightPlan dtype cast s!"{namePrefix}.o_proj.weight" #[hiddenSize, numHeads * headDim]
  let qNorm ← tensorOf? #[s!"{namePrefix}.q_norm.weight"] ⟨#[headDim], dtype⟩ cast
  let kNorm ← tensorOf? #[s!"{namePrefix}.k_norm.weight"] ⟨#[headDim], dtype⟩ cast
  return do
    let qNorm ← qNorm.mapM id
    let kNorm ← kNorm.mapM id
    return {
      q_proj := Tensor.detach (← qProj)
      k_proj := Tensor.detach (← kProj)
      v_proj := Tensor.detach (← vProj)
      o_proj := Tensor.detach (← oProj)
      q_norm := qNorm.map Tensor.detach
      k_norm := kNorm.map Tensor.detach }

private def qwenMLPPlan (namePrefix : String) (hiddenSize intermediateSize : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen.QwenMLP (device := device) hiddenSize intermediateSize dtype)) := do
  let gateProj ← weightPlan dtype cast s!"{namePrefix}.gate_proj.weight" #[intermediateSize, hiddenSize]
  let upProj ← weightPlan dtype cast s!"{namePrefix}.up_proj.weight" #[intermediateSize, hiddenSize]
  let downProj ← weightPlan dtype cast s!"{namePrefix}.down_proj.weight" #[hiddenSize, intermediateSize]
  return return {
    gate_proj := Tensor.detach (← gateProj)
    up_proj := Tensor.detach (← upProj)
    down_proj := Tensor.detach (← downProj) }

private def qwenLayerPlan (layerIdx : Nat) (cfg : TextConfig) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen.QwenLayer (device := device) cfg.hiddenSize cfg.numAttentionHeads cfg.numKeyValueHeads cfg.headDim cfg.intermediateSize dtype)) := do
  let p := s!"thinker.model.layers.{layerIdx}"
  let inputLayernorm ← rmsNormPlan s!"{p}.input_layernorm" cfg.hiddenSize cfg.rmsNormEps dtype cast
  let selfAttn ← qwenAttentionPlan s!"{p}.self_attn" cfg.hiddenSize cfg.numAttentionHeads cfg.numKeyValueHeads
    cfg.headDim dtype cast
  let postAttentionLayernorm ← rmsNormPlan s!"{p}.post_attention_layernorm" cfg.hiddenSize cfg.rmsNormEps dtype cast
  let mlp ← qwenMLPPlan s!"{p}.mlp" cfg.hiddenSize cfg.intermediateSize dtype cast
  return return {
    input_layernorm := ← inputLayernorm, self_attn := ← selfAttn
    post_attention_layernorm := ← postAttentionLayernorm, mlp := ← mlp }

private def textModelPlan (cfg : TextConfig) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen.Qwen3Model (device := device) (TextConfig.toQwenConfig cfg) dtype)) := do
  let embedTokens ← weightPlan dtype cast "thinker.model.embed_tokens.weight" #[cfg.vocabSize, cfg.hiddenSize]
  let layers ← vector fun (i : Fin cfg.numHiddenLayers) => qwenLayerPlan i cfg dtype cast
  let norm ← rmsNormPlan "thinker.model.norm" cfg.hiddenSize cfg.rmsNormEps dtype cast
  return return { embed_tokens := Tensor.detach (← embedTokens), layers := ← layers, norm := ← norm }

/-- The thinker at `dtype`. With `tied`, the output head is the token
embedding; otherwise it is `thinker.lm_head.weight`. The audio projection is
the identity, made on `device`. -/
private def thinkerPlan (cfg : ThinkerConfig) (dtype : DType) (cast : Bool)
    [DType.ConstantSupported dtype device]
    (tied : Option (PLift (ThinkerConfig.lmHeadOutDim cfg = cfg.textConfig.vocabSize))) :
    PlanM device (Build (Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)) := do
  let audioTower ← audioEncoderPlan cfg.audioConfig dtype cast
  let textModel ← textModelPlan cfg.textConfig dtype cast
  let lmHead : Build (Tensor { shape := #[ThinkerConfig.lmHeadOutDim cfg, cfg.textConfig.hiddenSize], dtype := dtype, device }) ←
    match tied with
    | some ⟨hTied⟩ => pure do return hTied ▸ (← textModel).embed_tokens
    | none =>
      weightPlan dtype cast "thinker.lm_head.weight" #[ThinkerConfig.lmHeadOutDim cfg, cfg.textConfig.hiddenSize]
  return do
    have h := cfg.audioMatchesText
    let eye : Tensor { dtype := dtype, device := device, shape := #[cfg.textConfig.hiddenSize, cfg.textConfig.hiddenSize] } :=
      Tensor.eyeFor (n := cfg.textConfig.hiddenSize) dtype device
    let audioProjectionWeight : Tensor { dtype := dtype, device := device, shape := #[cfg.textConfig.hiddenSize, cfg.audioConfig.outputDim] } := by
      simpa [h] using eye
    return {
      audioTower := ← audioTower
      textModel := ← textModel
      audioProjectionWeight
      audioProjectionBias := Tensor.zerosFor { shape := #[cfg.textConfig.hiddenSize], dtype := dtype, device }
      lmHead := Tensor.detach (← lmHead) }

namespace Qwen3ASRForConditionalGeneration

/-- Load Qwen3-ASR model from HuggingFace sharded SafeTensors directory onto
`device`. The model dtype is `dtype?`, every weight cast to it once
here, or else the stored dtype of the first audio convolution, which every
weight must have. -/
def loadSharded (modelDir : System.FilePath) (cfg : Qwen3ASRConfig) (device : Device) (dtype? : Option RealFloatingDType := none) :
    IO (Σ dtype : RealFloatingDType, Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype.val) cfg) := do
  let src ← Source.open modelDir
  let dtype ← match dtype? with
    | some dtype => pure dtype
    | none => src.floatingDType #["thinker.audio_tower.conv2d1.weight"]
  let thinkerCfg := cfg.thinkerConfig
  let tied ← if thinkerCfg.textConfig.tieWordEmbeddings then
      if h : ThinkerConfig.lmHeadOutDim thinkerCfg = thinkerCfg.textConfig.vocabSize then pure (some ⟨h⟩)
      else throw <| IO.userError "tie_word_embeddings needs an output head of vocab_size rows"
    else pure none
  let support ← dtype.val.acquireConstantSupport device
  let _ := support.down
  let thinker ← execute src device (thinkerPlan thinkerCfg dtype.val dtype?.isSome tied)
  pure ⟨dtype, { thinker, supportLanguages := cfg.supportLanguages }⟩

end Qwen3ASRForConditionalGeneration

end Tyr.Qwen3ASR
