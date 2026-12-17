/-
  Tyr/Model/Whisper/Weights.lean

  Pretrained weight loading for native Whisper model in Tyr.
-/
import Tyr.Model.Whisper.TypedOps
import Tyr.Core.TensorStruct
import Tyr.Lib.Checkpoint.Plan
import Tyr.Model.Whisper.Model
open Tyr.Module

namespace Tyr.Whisper

variable {device : Device}

open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

/-- The tensor `name` with shape `shape` at `dtype`. -/
private def weightPlan (dtype : DType) (name : String) (shape : Shape) :
    PlanM device (Build (Tensor { shape, dtype := dtype, device })) :=
  tensor name ⟨shape, dtype⟩

/-- The bias `name`, or zeros when the checkpoint has none. -/
private def biasPlan (dtype : DType) [DType.RealFloating dtype] (name : String) (dim : Nat) :
    PlanM device (Build (Tensor { shape := #[dim], dtype := dtype, device })) := do
  if ← present name then weightPlan dtype name #[dim] else zeros ⟨#[dim], dtype⟩

private def layerNormPlan (namePrefix : String) (dim : Nat) (eps : Float) (dtype : DType) :
    PlanM device (Build (LayerNorm (device := device) dim dtype)) := do
  let weight ← weightPlan dtype s!"{namePrefix}.weight" #[dim]
  let bias ← weightPlan dtype s!"{namePrefix}.bias" #[dim]
  return return { weight := Tensor.detach (← weight), bias := Tensor.detach (← bias), eps := ⟨eps⟩ }

private def attentionPlan (namePrefix : String) (dModel nHeads : Nat) (dtype : DType) [DType.RealFloating dtype] :
    PlanM device (Build (WhisperAttention (device := device) (dtype := dtype) dModel nHeads)) := do
  let qProjWeight ← weightPlan dtype s!"{namePrefix}.q_proj.weight" #[dModel, dModel]
  let kProjWeight ← weightPlan dtype s!"{namePrefix}.k_proj.weight" #[dModel, dModel]
  let vProjWeight ← weightPlan dtype s!"{namePrefix}.v_proj.weight" #[dModel, dModel]
  let outProjWeight ← weightPlan dtype s!"{namePrefix}.out_proj.weight" #[dModel, dModel]
  let qProjBias ← biasPlan dtype s!"{namePrefix}.q_proj.bias" dModel
  let kProjBias ← biasPlan dtype s!"{namePrefix}.k_proj.bias" dModel
  let vProjBias ← biasPlan dtype s!"{namePrefix}.v_proj.bias" dModel
  let outProjBias ← biasPlan dtype s!"{namePrefix}.out_proj.bias" dModel
  return return {
    qProjWeight := Tensor.detach (← qProjWeight)
    qProjBias := Tensor.detach (← qProjBias)
    kProjWeight := Tensor.detach (← kProjWeight)
    kProjBias := Tensor.detach (← kProjBias)
    vProjWeight := Tensor.detach (← vProjWeight)
    vProjBias := Tensor.detach (← vProjBias)
    outProjWeight := Tensor.detach (← outProjWeight)
    outProjBias := Tensor.detach (← outProjBias) }

private def encoderLayerPlan (layerIdx : Nat) (cfg : WhisperConfig) (dtype : DType) [DType.RealFloating dtype] :
    PlanM device (Build (WhisperEncoderLayer (device := device) (dtype := dtype) cfg)) := do
  let p := s!"model.encoder.layers.{layerIdx}"
  let selfAttn ← attentionPlan s!"{p}.self_attn" cfg.dModel cfg.encoderAttentionHeads dtype
  let selfAttnLayerNorm ← layerNormPlan s!"{p}.self_attn_layer_norm" cfg.dModel cfg.layerNormEps dtype
  let fc1Weight ← weightPlan dtype s!"{p}.fc1.weight" #[cfg.encoderFfnDim, cfg.dModel]
  let fc1Bias ← weightPlan dtype s!"{p}.fc1.bias" #[cfg.encoderFfnDim]
  let fc2Weight ← weightPlan dtype s!"{p}.fc2.weight" #[cfg.dModel, cfg.encoderFfnDim]
  let fc2Bias ← weightPlan dtype s!"{p}.fc2.bias" #[cfg.dModel]
  let finalLayerNorm ← layerNormPlan s!"{p}.final_layer_norm" cfg.dModel cfg.layerNormEps dtype
  return return {
    selfAttn := ← selfAttn
    selfAttnLayerNorm := ← selfAttnLayerNorm
    fc1Weight := Tensor.detach (← fc1Weight)
    fc1Bias := Tensor.detach (← fc1Bias)
    fc2Weight := Tensor.detach (← fc2Weight)
    fc2Bias := Tensor.detach (← fc2Bias)
    finalLayerNorm := ← finalLayerNorm }

private def decoderLayerPlan (layerIdx : Nat) (cfg : WhisperConfig) (dtype : DType) [DType.RealFloating dtype] :
    PlanM device (Build (WhisperDecoderLayer (device := device) (dtype := dtype) cfg)) := do
  let p := s!"model.decoder.layers.{layerIdx}"
  let selfAttn ← attentionPlan s!"{p}.self_attn" cfg.dModel cfg.decoderAttentionHeads dtype
  let selfAttnLayerNorm ← layerNormPlan s!"{p}.self_attn_layer_norm" cfg.dModel cfg.layerNormEps dtype
  let encoderAttn ← attentionPlan s!"{p}.encoder_attn" cfg.dModel cfg.decoderAttentionHeads dtype
  let encoderAttnLayerNorm ← layerNormPlan s!"{p}.encoder_attn_layer_norm" cfg.dModel cfg.layerNormEps dtype
  let fc1Weight ← weightPlan dtype s!"{p}.fc1.weight" #[cfg.decoderFfnDim, cfg.dModel]
  let fc1Bias ← weightPlan dtype s!"{p}.fc1.bias" #[cfg.decoderFfnDim]
  let fc2Weight ← weightPlan dtype s!"{p}.fc2.weight" #[cfg.dModel, cfg.decoderFfnDim]
  let fc2Bias ← weightPlan dtype s!"{p}.fc2.bias" #[cfg.dModel]
  let finalLayerNorm ← layerNormPlan s!"{p}.final_layer_norm" cfg.dModel cfg.layerNormEps dtype
  return return {
    selfAttn := ← selfAttn
    selfAttnLayerNorm := ← selfAttnLayerNorm
    encoderAttn := ← encoderAttn
    encoderAttnLayerNorm := ← encoderAttnLayerNorm
    fc1Weight := Tensor.detach (← fc1Weight)
    fc1Bias := Tensor.detach (← fc1Bias)
    fc2Weight := Tensor.detach (← fc2Weight)
    fc2Bias := Tensor.detach (← fc2Bias)
    finalLayerNorm := ← finalLayerNorm }

private def modelPlan (cfg : WhisperConfig) (dtype : DType) [DType.RealFloating dtype] :
    PlanM device (Build (WhisperModel (device := device) (dtype := dtype) cfg)) := do
  let encoderConv1Weight ← weightPlan dtype "model.encoder.conv1.weight" #[cfg.dModel, cfg.numMelBins, 3]
  let encoderConv1Bias ← weightPlan dtype "model.encoder.conv1.bias" #[cfg.dModel]
  let encoderConv2Weight ← weightPlan dtype "model.encoder.conv2.weight" #[cfg.dModel, cfg.dModel, 3]
  let encoderConv2Bias ← weightPlan dtype "model.encoder.conv2.bias" #[cfg.dModel]
  let encoderPositionalEmbedding ←
    weightPlan dtype "model.encoder.embed_positions.weight" #[cfg.maxSourcePositions, cfg.dModel]
  let encoderLayers ← vector fun (i : Fin cfg.encoderLayers) => encoderLayerPlan i cfg dtype
  let encoderLayerNorm ← layerNormPlan "model.encoder.layer_norm" cfg.dModel cfg.layerNormEps dtype
  let decoderTokenEmbedding ← weightPlan dtype "model.decoder.embed_tokens.weight" #[cfg.vocabSize, cfg.dModel]
  let decoderPositionalEmbedding ←
    weightPlan dtype "model.decoder.embed_positions.weight" #[cfg.maxTargetPositions, cfg.dModel]
  let decoderLayers ← vector fun (i : Fin cfg.decoderLayers) => decoderLayerPlan i cfg dtype
  let decoderLayerNorm ← layerNormPlan "model.decoder.layer_norm" cfg.dModel cfg.layerNormEps dtype
  return return {
    encoderConv1Weight := Tensor.detach (← encoderConv1Weight)
    encoderConv1Bias := Tensor.detach (← encoderConv1Bias)
    encoderConv2Weight := Tensor.detach (← encoderConv2Weight)
    encoderConv2Bias := Tensor.detach (← encoderConv2Bias)
    encoderPositionalEmbedding := Tensor.detach (← encoderPositionalEmbedding)
    encoderLayers := ← encoderLayers
    encoderLayerNorm := ← encoderLayerNorm
    decoderTokenEmbedding := Tensor.detach (← decoderTokenEmbedding)
    decoderPositionalEmbedding := Tensor.detach (← decoderPositionalEmbedding)
    decoderLayers := ← decoderLayers
    decoderLayerNorm := ← decoderLayerNorm }

namespace WhisperForConditionalGeneration

/-- The model at `dtype`. Its output projection is the decoder's token
embedding when the checkpoint has no `proj_out.weight`. -/
def plan (cfg : WhisperConfig) (dtype : DType) [DType.RealFloating dtype] :
    PlanM device (Build (WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)) := do
  let model ← modelPlan cfg dtype
  let projOut? ← tensorOf? #["proj_out.weight"] ⟨#[cfg.vocabSize, cfg.dModel], dtype⟩
  return do
    let model ← model
    match projOut? with
    | some w => return { model, projOut := Tensor.detach (← w) }
    | none => return { model, projOut := model.decoderTokenEmbedding }

/-- Load the checkpoint in `modelDir`. The model dtype is `dtype?`, or else the
stored dtype of its first convolution; every weight is converted to it as it is
loaded. -/
def loadSharded (modelDir : System.FilePath) (cfg : WhisperConfig) (device : Device)
    (dtype? : Option RealFloatingDType := none) :
    IO (Σ dtype : RealFloatingDType, WhisperForConditionalGeneration (device := device) (dtype := dtype.val) cfg) := do
  let src ← Source.open modelDir
  let dtype ← match dtype? with
    | some dtype => pure dtype
    | none => src.floatingDType #["model.encoder.conv1.weight"]
  pure ⟨dtype, ← execute src device (plan cfg dtype.val)⟩

end WhisperForConditionalGeneration

end Tyr.Whisper
