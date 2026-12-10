/-
  Tyr/Model/Qwen3TTS/Weights.lean

  Pretrained weight loading for the Lean Qwen3-TTS port.
  Loads talker and code-predictor weights from HuggingFace-style sharded
  SafeTensors directories so generation can use real checkpoint tensors.
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.TensorStruct
import Tyr.IO.SafeTensors.Execute
import Tyr.Lib.Module.RMSNorm
import Tyr.Model.Qwen3TTS.Model
open Tyr.Attention Tyr.Module

namespace Tyr.Qwen3TTS

variable {device : Device} {dtype : RealFloatingDType}

open Tyr.SafeTensors (Source PlanM Build execute)
open Tyr.SafeTensors.PlanM

/-- The tensor `name` at the component dtype: its stored dtype must be the
component's unless `cast`, which converts it once as it is loaded. -/
private def weightPlan (cast : Bool) (name : String) (s : Shape) :
    PlanM device (Build (Tensor { shape := s, dtype := dtype.val, device })) :=
  tensorOf #[name] ⟨s, dtype.val⟩ cast

private def rmsNormPlan (cast : Bool) (name : String) (dim : Nat) (eps : Float) :
    PlanM device (Build (RMSNorm (device := device) dim dtype.val)) := do
  let w ← weightPlan cast s!"{name}.weight" #[dim]
  return return { weight := Tensor.detach (← w), eps := ⟨eps⟩ }

/-- A decoder layer under the prefix `p`: attention, MLP and the two norms. -/
private def layerPartsPlan (cast : Bool) (p : String)
    (hiddenSize numHeads numKVHeads headDim intermediateSize : Nat) (eps : Float) :
    PlanM device (Build (RMSNorm (device := device) hiddenSize dtype.val
      × GroupedQueryAttention (device := device) hiddenSize numHeads numKVHeads headDim dtype.val
      × RMSNorm (device := device) hiddenSize dtype.val
      × Qwen.QwenMLP (device := device) hiddenSize intermediateSize dtype.val)) := do
  let sp := s!"{p}.self_attn"
  let mp := s!"{p}.mlp"
  let q_proj ← weightPlan cast s!"{sp}.q_proj.weight" #[numHeads * headDim, hiddenSize]
  let k_proj ← weightPlan cast s!"{sp}.k_proj.weight" #[numKVHeads * headDim, hiddenSize]
  let v_proj ← weightPlan cast s!"{sp}.v_proj.weight" #[numKVHeads * headDim, hiddenSize]
  let o_proj ← weightPlan cast s!"{sp}.o_proj.weight" #[hiddenSize, numHeads * headDim]
  let q_norm ← tensorOf? #[s!"{sp}.q_norm.weight"] ⟨#[headDim], dtype.val⟩ cast
  let k_norm ← tensorOf? #[s!"{sp}.k_norm.weight"] ⟨#[headDim], dtype.val⟩ cast
  let gate_proj ← weightPlan cast s!"{mp}.gate_proj.weight" #[intermediateSize, hiddenSize]
  let up_proj ← weightPlan cast s!"{mp}.up_proj.weight" #[intermediateSize, hiddenSize]
  let down_proj ← weightPlan cast s!"{mp}.down_proj.weight" #[hiddenSize, intermediateSize]
  let input_layernorm ← rmsNormPlan cast s!"{p}.input_layernorm" hiddenSize eps
  let post_attention_layernorm ← rmsNormPlan cast s!"{p}.post_attention_layernorm" hiddenSize eps
  return do
    let q_norm ← q_norm.mapM id
    let k_norm ← k_norm.mapM id
    return (← input_layernorm,
      { q_proj := Tensor.detach (← q_proj)
        k_proj := Tensor.detach (← k_proj)
        v_proj := Tensor.detach (← v_proj)
        o_proj := Tensor.detach (← o_proj)
        q_norm := q_norm.map Tensor.detach
        k_norm := k_norm.map Tensor.detach },
      ← post_attention_layernorm,
      { gate_proj := Tensor.detach (← gate_proj)
        up_proj := Tensor.detach (← up_proj)
        down_proj := Tensor.detach (← down_proj) })

private def talkerLayerPlan (cast : Bool) (layerIdx : Nat) (cfg : TalkerConfig) :
    PlanM device (Build (TalkerLayer (device := device) (dtype := dtype) cfg)) := do
  let parts ← layerPartsPlan (dtype := dtype) cast s!"talker.model.layers.{layerIdx}"
    cfg.hiddenSize cfg.numAttentionHeads cfg.numKeyValueHeads cfg.headDim cfg.intermediateSize cfg.rmsNormEps
  return do
    let (input_layernorm, self_attn, post_attention_layernorm, mlp) ← parts
    return { input_layernorm, self_attn, post_attention_layernorm, mlp }

private def codePredictorLayerPlan (cast : Bool) (layerIdx : Nat) (cfg : TalkerConfig) :
    PlanM device (Build (CodePredictorLayer (device := device) (dtype := dtype) cfg.codePredictorConfig)) := do
  let cp := cfg.codePredictorConfig
  let parts ← layerPartsPlan (dtype := dtype) cast s!"talker.code_predictor.model.layers.{layerIdx}"
    cp.hiddenSize cp.numAttentionHeads cp.numKeyValueHeads cp.headDim cp.intermediateSize cp.rmsNormEps
  return do
    let (input_layernorm, self_attn, post_attention_layernorm, mlp) ← parts
    return { input_layernorm, self_attn, post_attention_layernorm, mlp }

private def projectionWeightName : String := "talker.code_predictor.small_to_mtp_projection.weight"
private def projectionBiasName : String := "talker.code_predictor.small_to_mtp_projection.bias"

/-- The projection into the code predictor: the stored weight and bias, or,
when the checkpoint has neither and the hidden sizes agree, the identity and
zeros, for which `identity` is the support of the component dtype on `device`. -/
private def codePredictorProjectionPlan (cast : Bool) (cfg : TalkerConfig)
    (identity : Option (PLift (DType.ConstantSupported dtype.val device))) :
    PlanM device (Build (Tensor { shape := #[cfg.codePredictorConfig.hiddenSize, cfg.hiddenSize], dtype := dtype.val, device := device }
      × Tensor { shape := #[cfg.codePredictorConfig.hiddenSize], dtype := dtype.val, device := device })) := do
  let cp := cfg.codePredictorConfig
  let stored : PlanM device _ := do
    let w ← weightPlan (dtype := dtype) cast projectionWeightName #[cp.hiddenSize, cfg.hiddenSize]
    let b ← weightPlan (dtype := dtype) cast projectionBiasName #[cp.hiddenSize]
    return return (Tensor.detach (← w), Tensor.detach (← b))
  if (← present projectionWeightName) || (← present projectionBiasName) then
    stored
  else
    match identity with
    | some ⟨_⟩ =>
      if hSame : cp.hiddenSize = cfg.hiddenSize then
        return return (
          (Tensor.eyeFor (n := cp.hiddenSize) dtype.val device).reshape
            #[cfg.codePredictorConfig.hiddenSize, cfg.hiddenSize] (by simp [cp, hSame]),
          Tensor.zerosFor { shape := #[cp.hiddenSize], dtype := dtype.val, device })
      else stored
    | none => stored

private def talkerModelPlan (cast : Bool) (cfg : TalkerConfig) :
    PlanM device (Build (TalkerModel (device := device) (dtype := dtype) cfg)) := do
  let codecEmbedding ← weightPlan cast "talker.model.codec_embedding.weight" #[cfg.vocabSize, cfg.hiddenSize]
  let textEmbedding ← weightPlan cast "talker.model.text_embedding.weight" #[cfg.textVocabSize, cfg.textHiddenSize]
  let textProjectionFc1 ← weightPlan cast "talker.text_projection.linear_fc1.weight"
    #[cfg.textHiddenSize, cfg.textHiddenSize]
  let textProjectionFc1Bias ← weightPlan cast "talker.text_projection.linear_fc1.bias" #[cfg.textHiddenSize]
  let textProjectionFc2 ← weightPlan cast "talker.text_projection.linear_fc2.weight"
    #[cfg.hiddenSize, cfg.textHiddenSize]
  let textProjectionFc2Bias ← weightPlan cast "talker.text_projection.linear_fc2.bias" #[cfg.hiddenSize]
  let layers ← vector fun (i : Fin cfg.numHiddenLayers) => talkerLayerPlan cast i cfg
  let norm ← rmsNormPlan cast "talker.model.norm" cfg.hiddenSize cfg.rmsNormEps
  return return {
    codecEmbedding := Tensor.detach (← codecEmbedding)
    textEmbedding := Tensor.detach (← textEmbedding)
    textProjectionFc1 := Tensor.detach (← textProjectionFc1)
    textProjectionFc1Bias := Tensor.detach (← textProjectionFc1Bias)
    textProjectionFc2 := Tensor.detach (← textProjectionFc2)
    textProjectionFc2Bias := Tensor.detach (← textProjectionFc2Bias)
    layers := ← layers
    norm := ← norm }

private def codePredictorPlan (cast : Bool) (cfg : TalkerConfig)
    (identity : Option (PLift (DType.ConstantSupported dtype.val device))) :
    PlanM device (Build (TalkerCodePredictor (device := device) (dtype := dtype) cfg)) := do
  let cp := cfg.codePredictorConfig
  let inputEmbeddings ← vector fun (i : Fin (cfg.numCodeGroups - 1)) => do
    let emb ← weightPlan (dtype := dtype) cast s!"talker.code_predictor.model.codec_embedding.{i}.weight"
      #[cp.vocabSize, cfg.hiddenSize]
    return return Tensor.detach (← emb)
  let projection ← codePredictorProjectionPlan cast cfg identity
  let layers ← vector fun (i : Fin cp.numHiddenLayers) => codePredictorLayerPlan cast i cfg
  let norm ← rmsNormPlan cast "talker.code_predictor.model.norm" cp.hiddenSize cp.rmsNormEps
  let lmHeads ← vector fun (i : Fin (cfg.numCodeGroups - 1)) => do
    let head ← weightPlan (dtype := dtype) cast s!"talker.code_predictor.lm_head.{i}.weight"
      #[cp.vocabSize, cp.hiddenSize]
    return return Tensor.detach (← head)
  return do
    let (inputProjection, inputProjectionBias) ← projection
    return {
      inputEmbeddings := ← inputEmbeddings, inputProjection, inputProjectionBias
      layers := ← layers, norm := ← norm, lmHeads := ← lmHeads }

private def talkerPlan (cast : Bool) (cfg : TalkerConfig)
    (identity : Option (PLift (DType.ConstantSupported dtype.val device))) :
    PlanM device (Build (TalkerForConditionalGeneration (device := device) (dtype := dtype) cfg)) := do
  let model ← talkerModelPlan cast cfg
  let codePredictor ← codePredictorPlan cast cfg identity
  let codecHead ← weightPlan cast "talker.codec_head.weight" #[cfg.vocabSize, cfg.hiddenSize]
  return return { model := ← model, codePredictor := ← codePredictor, codecHead := Tensor.detach (← codecHead) }

private def timeDelayNetBlockPlan (cast : Bool) (namePrefix : String)
    (inChannels outChannels kernelSize dilation : Nat) :
    PlanM device (Build (TimeDelayNetBlock (device := device) (dtype := dtype) inChannels outChannels kernelSize dilation)) := do
  let weight ← weightPlan cast s!"{namePrefix}.conv.weight" #[outChannels, inChannels, kernelSize]
  let bias ← weightPlan cast s!"{namePrefix}.conv.bias" #[outChannels]
  return return { weight := Tensor.detach (← weight), bias := Tensor.detach (← bias) }

private def squeezeExcitationBlockPlan (cast : Bool) (namePrefix : String) (channels seChannels : Nat) :
    PlanM device (Build (SqueezeExcitationBlock (device := device) (dtype := dtype) channels seChannels)) := do
  let conv1Weight ← weightPlan cast s!"{namePrefix}.conv1.weight" #[seChannels, channels, 1]
  let conv1Bias ← weightPlan cast s!"{namePrefix}.conv1.bias" #[seChannels]
  let conv2Weight ← weightPlan cast s!"{namePrefix}.conv2.weight" #[channels, seChannels, 1]
  let conv2Bias ← weightPlan cast s!"{namePrefix}.conv2.bias" #[channels]
  return return {
    conv1Weight := Tensor.detach (← conv1Weight)
    conv1Bias := Tensor.detach (← conv1Bias)
    conv2Weight := Tensor.detach (← conv2Weight)
    conv2Bias := Tensor.detach (← conv2Bias) }

private def res2NetBlockPlan (cast : Bool) (namePrefix : String) (channels scale kernelSize dilation : Nat) :
    PlanM device (Build (Res2NetBlock (device := device) (dtype := dtype) channels scale kernelSize dilation)) := do
  let blocks ← vector fun (i : Fin (scale - 1)) =>
    timeDelayNetBlockPlan (dtype := dtype) cast s!"{namePrefix}.blocks.{i}"
      (channels / scale) (channels / scale) kernelSize dilation
  return return { blocks := ← blocks }

private def squeezeExcitationRes2NetBlockPlan (cast : Bool) (namePrefix : String)
    (inChannels outChannels res2netScale seChannels kernelSize dilation : Nat) :
    PlanM device (Build (SqueezeExcitationRes2NetBlock (device := device) (dtype := dtype) inChannels outChannels res2netScale seChannels kernelSize dilation)) := do
  let tdnn1 ← timeDelayNetBlockPlan cast s!"{namePrefix}.tdnn1" inChannels outChannels 1 1
  let res2net ← res2NetBlockPlan cast s!"{namePrefix}.res2net_block" outChannels res2netScale kernelSize dilation
  let tdnn2 ← timeDelayNetBlockPlan cast s!"{namePrefix}.tdnn2" outChannels outChannels 1 1
  let seBlock ← squeezeExcitationBlockPlan cast s!"{namePrefix}.se_block" outChannels seChannels
  return return { tdnn1 := ← tdnn1, res2net := ← res2net, tdnn2 := ← tdnn2, seBlock := ← seBlock }

private def attentiveStatisticsPoolingPlan (cast : Bool) (namePrefix : String) (channels attentionChannels : Nat) :
    PlanM device (Build (AttentiveStatisticsPooling (device := device) (dtype := dtype) channels attentionChannels)) := do
  let tdnn ← timeDelayNetBlockPlan cast s!"{namePrefix}.tdnn" (channels * 3) attentionChannels 1 1
  let convWeight ← weightPlan cast s!"{namePrefix}.conv.weight" #[channels, attentionChannels, 1]
  let convBias ← weightPlan cast s!"{namePrefix}.conv.bias" #[channels]
  return return {
    tdnn := ← tdnn
    convWeight := Tensor.detach (← convWeight)
    convBias := Tensor.detach (← convBias)
    eps := 1e-12 }

private def speakerEncoderPlan (cast : Bool) (cfg : SpeakerEncoderConfig) :
    PlanM device (Build (SpeakerEncoder (device := device) (dtype := dtype) cfg)) := do
  let c0 := cfg.encChannels[0]
  let c1 := cfg.encChannels[1]
  let c2 := cfg.encChannels[2]
  let c3 := cfg.encChannels[3]
  let c4 := cfg.encChannels[4]
  let k0 := cfg.encKernelSizes[0]
  let k1 := cfg.encKernelSizes[1]
  let k2 := cfg.encKernelSizes[2]
  let k3 := cfg.encKernelSizes[3]
  let k4 := cfg.encKernelSizes[4]
  let d0 := cfg.encDilations[0]
  let d1 := cfg.encDilations[1]
  let d2 := cfg.encDilations[2]
  let d3 := cfg.encDilations[3]
  let d4 := cfg.encDilations[4]
  let mfaIn := c1 + c2 + c3
  let tdnn0 ← timeDelayNetBlockPlan cast "speaker_encoder.blocks.0" cfg.melDim c0 k0 d0
  let block1 ← squeezeExcitationRes2NetBlockPlan cast "speaker_encoder.blocks.1" c0 c1 cfg.encRes2NetScale cfg.encSeChannels k1 d1
  let block2 ← squeezeExcitationRes2NetBlockPlan cast "speaker_encoder.blocks.2" c1 c2 cfg.encRes2NetScale cfg.encSeChannels k2 d2
  let block3 ← squeezeExcitationRes2NetBlockPlan cast "speaker_encoder.blocks.3" c2 c3 cfg.encRes2NetScale cfg.encSeChannels k3 d3
  let mfa ← timeDelayNetBlockPlan cast "speaker_encoder.mfa" mfaIn c4 k4 d4
  let asp ← attentiveStatisticsPoolingPlan cast "speaker_encoder.asp" c4 cfg.encAttentionChannels
  let fcWeight ← weightPlan cast "speaker_encoder.fc.weight" #[cfg.encDim, c4 * 2, 1]
  let fcBias ← weightPlan cast "speaker_encoder.fc.bias" #[cfg.encDim]
  return return {
    tdnn0 := ← tdnn0
    block1 := ← block1
    block2 := ← block2
    block3 := ← block3
    mfa := ← mfa
    asp := ← asp
    fcWeight := Tensor.detach (← fcWeight)
    fcBias := Tensor.detach (← fcBias) }

namespace Qwen3TTSForConditionalGeneration

/-- Load Qwen3-TTS from a sharded SafeTensors model directory: the talker
    and its code predictor and, for base models, the ECAPA speaker encoder.
    Both components take `dtype?`, every weight cast to it once here, or else
    their stored dtype, which each of their weights must have. -/
def loadSharded
    (modelDir : System.FilePath)
    (cfg : Qwen3TTSConfig)
    (targetDevice : Device)
    (dtype? : Option RealFloatingDType := none)
    : IO (Σ dtypes : DTypeLayout, Qwen3TTSForConditionalGeneration (device := targetDevice) cfg dtypes) := do
  let cast := dtype?.isSome
  let src ← Source.open modelDir
  let stored (name : String) : IO RealFloatingDType :=
    match dtype? with
    | some dtype => pure dtype
    | none => src.floatingDType #[name]
  let talkerDType ← stored "talker.model.codec_embedding.weight"
  -- The identity projection is needed only when the checkpoint stores none.
  let identity ← if src.contains projectionWeightName || src.contains projectionBiasName then pure none
    else some <$> talkerDType.val.acquireConstantSupport targetDevice
  if cfg.ttsModelType == "base" then
    let speakerDType ← stored "speaker_encoder.blocks.0.conv.weight"
    let dtypes : DTypeLayout := { talker := talkerDType, speaker := speakerDType }
    let plan : PlanM targetDevice (Build (Qwen3TTSForConditionalGeneration (device := targetDevice) cfg dtypes)) := do
      let talker ← talkerPlan (dtype := talkerDType) cast cfg.talkerConfig identity
      let speakerEncoder ← speakerEncoderPlan (dtype := speakerDType) cast cfg.speakerEncoderConfig
      return return { talker := ← talker, speakerEncoder := some (← speakerEncoder) }
    return ⟨dtypes, ← execute src targetDevice plan⟩
  else
    let dtypes : DTypeLayout := { talker := talkerDType, speaker := talkerDType }
    let plan : PlanM targetDevice (Build (Qwen3TTSForConditionalGeneration (device := targetDevice) cfg dtypes)) := do
      let talker ← talkerPlan (dtype := talkerDType) cast cfg.talkerConfig identity
      return return { talker := ← talker, speakerEncoder := none }
    return ⟨dtypes, ← execute src targetDevice plan⟩

end Qwen3TTSForConditionalGeneration

end Tyr.Qwen3TTS
