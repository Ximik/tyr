/-
  Tyr/Model/Qwen3TTS/SpeechTokenizer.lean

  Lean-native Qwen3-TTS 12Hz speech-tokenizer decoder (codes -> waveform).
  This mirrors the Python `Qwen3TTSTokenizerV2Decoder` compute path using real
  `speech_tokenizer/model.safetensors` weights.

  Scope in this module:
  - pure Lean decoder compute
  - real weight loading from SafeTensors
  - native WAV emission via Tyr runtime

  Note: this implementation currently targets the released 12Hz config
  (16 quantizers, 1024 latent dim, 2x convnext upsample, 4 decoder blocks).
-/
import Tyr.Core.Typed.Neural
import Tyr.Lib.Checkpoint.Plan
import Tyr.Model.Qwen3TTS.SpeechTokenizerDTypes
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.RMSNorm
import Tyr.Lib.RoPE
import Tyr.IO.ConfigJson
import Tyr.Core.Typed.Indices
open Tyr.Module

namespace Tyr.Qwen3TTS

variable {device : Device} {dtypes : SpeechTokenizerDTypes}

open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

open Lean

/-! ## Config parsing -/

/-- Qwen3-TTS 12 Hz tokenizer metadata. The Mimi encoder and the waveform
decoder architectures are fixed and `fromJson` rejects any other value; only the
encoder's codebook split varies between tokenizer variants. -/
structure SpeechTokenizer12HzConfig where
  /-- Codebooks the encoder computes. -/
  encoderNumQuantizers : Nat := 32
  /-- Leading codebooks Qwen emits. -/
  encoderValidNumQuantizers : Nat := 16
  encoderNumSemanticQuantizers : Nat := 1
  /-- At least one semantic and one acoustic codebook among those emitted, all of
      them computed by the encoder; checked when the config is built. -/
  quantizerSplit : 1 ≤ encoderNumSemanticQuantizers ∧
      encoderNumSemanticQuantizers < encoderValidNumQuantizers ∧
      encoderValidNumQuantizers ≤ encoderNumQuantizers := by decide
  deriving Repr

namespace SpeechTokenizer12HzConfig

open ConfigJson

def inputSampleRate (_cfg : SpeechTokenizer12HzConfig) : PosNat := 24000
def encodeDownsampleRate (_cfg : SpeechTokenizer12HzConfig) : Nat := 1920
def outputSampleRate (_cfg : SpeechTokenizer12HzConfig) : PosNat := 24000
def decodeUpsampleRate (_cfg : SpeechTokenizer12HzConfig) : Nat := 1920

private def requireNats (j : Json) (pins : List (String × Nat)) : Except String Unit :=
  pins.forM fun (key, value) => requireEq j key value

def fromJson (root : Json) (defaults : SpeechTokenizer12HzConfig := {}) :
    Except String SpeechTokenizer12HzConfig := do
  requireNats root [("input_sample_rate", 24000), ("output_sample_rate", 24000),
    ("encode_downsample_rate", 1920), ("decode_upsample_rate", 1920)]
  if let some d ← objectField? root "decoder_config" then
    requireNats d [("codebook_size", 2048), ("codebook_dim", 512), ("latent_dim", 1024),
      ("hidden_size", 512), ("intermediate_size", 1024), ("head_dim", 64),
      ("num_attention_heads", 16), ("num_key_value_heads", 16), ("num_hidden_layers", 8),
      ("num_quantizers", 16), ("num_semantic_quantizers", 1), ("sliding_window", 72),
      ("decoder_dim", 1536)]
    requireEq d "upsample_rates" (#[8, 5, 4, 3] : Array Nat)
    requireEq d "upsampling_ratios" (#[2, 2] : Array Nat)
  let encoder ← objectField? root "encoder_config"
  if let some e := encoder then
    requireNats e [("codebook_size", 2048), ("codebook_dim", 256), ("hidden_size", 512),
      ("intermediate_size", 2048), ("head_dim", 64), ("num_attention_heads", 8),
      ("num_key_value_heads", 8), ("num_hidden_layers", 8), ("sliding_window", 250),
      ("sampling_rate", 24000)]
    requireEq e "upsampling_ratios" (#[8, 6, 5, 4] : Array Nat)
    requireEq e "norm_eps" (1e-5 : Float)
    requireEq e "rope_theta" (10000.0 : Float)
  let encoderNumQuantizers ← match encoder with
    | some e => fieldD? e "num_quantizers" defaults.encoderNumQuantizers
    | none => pure defaults.encoderNumQuantizers
  let encoderNumSemanticQuantizers ← match encoder with
    | some e => fieldD? e "num_semantic_quantizers" defaults.encoderNumSemanticQuantizers
    | none => pure defaults.encoderNumSemanticQuantizers
  let encoderValidNumQuantizers ← fieldD? root "encoder_valid_num_quantizers" defaults.encoderValidNumQuantizers
  let ⟨hSplit⟩ ← if h : 1 ≤ encoderNumSemanticQuantizers ∧
      encoderNumSemanticQuantizers < encoderValidNumQuantizers ∧
      encoderValidNumQuantizers ≤ encoderNumQuantizers then pure (PLift.up h) else
    throw s!"Unsupported encoder quantizer split: semantic={encoderNumSemanticQuantizers}, valid={encoderValidNumQuantizers}, available={encoderNumQuantizers} (need 1 <= semantic < valid <= available)"
  pure { encoderNumQuantizers, encoderValidNumQuantizers, encoderNumSemanticQuantizers, quantizerSplit := hSplit }

/-- Load tokenizer config from `speech_tokenizer/config.json`. -/
def loadFromFile (path : System.FilePath) (defaults : SpeechTokenizer12HzConfig := {}) :
    IO SpeechTokenizer12HzConfig := do
  IO.ofExcept (fromJson (← parseFile path) defaults)

/-- Semantic and acoustic codebooks the encoder emits. -/
def encoderCodebookCounts (cfg : SpeechTokenizer12HzConfig) : Nat × Nat :=
  (cfg.encoderNumSemanticQuantizers, cfg.encoderValidNumQuantizers - cfg.encoderNumSemanticQuantizers)

end SpeechTokenizer12HzConfig

/-! ## Decoder parameters -/

/-- The tensor `name` at `dtype`, as stored. -/
private def frozenPlan {dtype : DType} (name : String) (s : Shape) :
    PlanM device (Build (Tensor { shape := s, dtype := dtype, device := device })) := do
  let t ← tensor name ⟨s, dtype⟩
  return return Tensor.detach (← t)

private def addBias3d {batch channels frames : Nat}
    (x : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device })
    (bias : Tensor { shape := #[channels], dtype := dtypes.compute.val, device := device }) : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } :=
  let b : Tensor { shape := #[1, channels, 1], dtype := dtypes.compute.val, device := device } := Tensor.reshape bias #[1, channels, 1]
  Tensor.add x (Tensor.broadcastTo b #[batch, channels, frames])

private def scale3d {batch seq dim : Nat}
    (x : Tensor { shape := #[batch, seq, dim], dtype := dtypes.compute.val, device := device })
    (scale : Tensor { shape := #[dim], dtype := dtypes.compute.val, device := device }) : Tensor { shape := #[batch, seq, dim], dtype := dtypes.compute.val, device := device } :=
  let s : Tensor { shape := #[1, 1, dim], dtype := dtypes.compute.val, device := device } := Tensor.reshape scale #[1, 1, dim]
  Tensor.mul x (Tensor.broadcastTo s #[batch, seq, dim])

private def clampWave {s : Shape} (x : Tensor { shape := s, dtype := dtypes.compute.val, device := device }) : Tensor { shape := s, dtype := dtypes.compute.val, device := device } :=
  Tensor.clampFloat x (-1.0) 1.0

private def clampMin1d {n : Nat} {dtype : DType} [DType.Numeric dtype]
    [DType.Ordered dtype] [DType.Promotes dtype dtype dtype]
    (x : Tensor { shape := #[n], dtype, device := device }) (minVal : Float)
    : Tensor { shape := #[n], dtype, device := device } :=
  let minT := Tensor.castLike x (Tensor.full #[n] minVal false x.device)
  Tensor.maximum x minT

structure QuantizerCodebook (dtypes : SpeechTokenizerDTypes := float32SpeechTokenizerDTypes) where
  clusterUsage : Tensor { shape := #[2048], dtype := dtypes.usage, device := device }
  embeddingSum : Tensor { shape := #[2048, 256], dtype := dtypes.sum, device := device }
  deriving TensorStruct

structure RVQDecode (dtypes : SpeechTokenizerDTypes := float32SpeechTokenizerDTypes) (count : Nat) where
  outputProj : Tensor { shape := #[512, 256, 1], dtype := dtypes.compute.val, device := device }
  codebooks : Vector (QuantizerCodebook (device := device) (dtypes := dtypes)) count
  deriving TensorStruct

structure DecoderTransformerLayer (dtypes : SpeechTokenizerDTypes := float32SpeechTokenizerDTypes) where
  inputLayernormWeight : Tensor { shape := #[512], dtype := dtypes.compute.val, device := device }
  qProj : Tensor { shape := #[1024, 512], dtype := dtypes.compute.val, device := device }
  kProj : Tensor { shape := #[1024, 512], dtype := dtypes.compute.val, device := device }
  vProj : Tensor { shape := #[1024, 512], dtype := dtypes.compute.val, device := device }
  oProj : Tensor { shape := #[512, 1024], dtype := dtypes.compute.val, device := device }
  selfAttnLayerScale : Tensor { shape := #[512], dtype := dtypes.compute.val, device := device }
  postAttentionLayernormWeight : Tensor { shape := #[512], dtype := dtypes.compute.val, device := device }
  gateProj : Tensor { shape := #[1024, 512], dtype := dtypes.compute.val, device := device }
  upProj : Tensor { shape := #[1024, 512], dtype := dtypes.compute.val, device := device }
  downProj : Tensor { shape := #[512, 1024], dtype := dtypes.compute.val, device := device }
  mlpLayerScale : Tensor { shape := #[512], dtype := dtypes.compute.val, device := device }
  deriving TensorStruct

structure UpsampleConvNeXtBlock (dtypes : SpeechTokenizerDTypes := float32SpeechTokenizerDTypes) where
  dwconvWeight : Tensor { shape := #[1024, 1, 7], dtype := dtypes.compute.val, device := device }
  dwconvBias : Tensor { shape := #[1024], dtype := dtypes.compute.val, device := device }
  normWeight : Tensor { shape := #[1024], dtype := dtypes.compute.val, device := device }
  normBias : Tensor { shape := #[1024], dtype := dtypes.compute.val, device := device }
  pwconv1Weight : Tensor { shape := #[4096, 1024], dtype := dtypes.compute.val, device := device }
  pwconv1Bias : Tensor { shape := #[4096], dtype := dtypes.compute.val, device := device }
  pwconv2Weight : Tensor { shape := #[1024, 4096], dtype := dtypes.compute.val, device := device }
  pwconv2Bias : Tensor { shape := #[1024], dtype := dtypes.compute.val, device := device }
  gamma : Tensor { shape := #[1024], dtype := dtypes.compute.val, device := device }
  deriving TensorStruct

structure UpsampleStage (dtypes : SpeechTokenizerDTypes := float32SpeechTokenizerDTypes) where
  transConvWeight : Tensor { shape := #[1024, 1024, 2], dtype := dtypes.compute.val, device := device }
  transConvBias : Tensor { shape := #[1024], dtype := dtypes.compute.val, device := device }
  convNeXt : (UpsampleConvNeXtBlock (device := device) (dtypes := dtypes))
  deriving TensorStruct

structure DecoderResidualUnit (dim dilation : Nat) (dtypes : SpeechTokenizerDTypes := float32SpeechTokenizerDTypes) where
  act1Alpha : Tensor { shape := #[dim], dtype := dtypes.compute.val, device := device }
  act1Beta : Tensor { shape := #[dim], dtype := dtypes.compute.val, device := device }
  conv1Weight : Tensor { shape := #[dim, dim, 7], dtype := dtypes.compute.val, device := device }
  conv1Bias : Tensor { shape := #[dim], dtype := dtypes.compute.val, device := device }
  act2Alpha : Tensor { shape := #[dim], dtype := dtypes.compute.val, device := device }
  act2Beta : Tensor { shape := #[dim], dtype := dtypes.compute.val, device := device }
  conv2Weight : Tensor { shape := #[dim, dim, 1], dtype := dtypes.compute.val, device := device }
  conv2Bias : Tensor { shape := #[dim], dtype := dtypes.compute.val, device := device }
  deriving TensorStruct

structure DecoderBlock (inDim outDim upRate : Nat) (dtypes : SpeechTokenizerDTypes := float32SpeechTokenizerDTypes) where
  snakeAlpha : Tensor { shape := #[inDim], dtype := dtypes.compute.val, device := device }
  snakeBeta : Tensor { shape := #[inDim], dtype := dtypes.compute.val, device := device }
  transWeight : Tensor { shape := #[inDim, outDim, 2 * upRate], dtype := dtypes.compute.val, device := device }
  transBias : Tensor { shape := #[outDim], dtype := dtypes.compute.val, device := device }
  res1 : DecoderResidualUnit (device := device) (dtypes := dtypes) outDim 1
  res2 : DecoderResidualUnit (device := device) (dtypes := dtypes) outDim 3
  res3 : DecoderResidualUnit (device := device) (dtypes := dtypes) outDim 9
  deriving TensorStruct

structure SpeechTokenizer12HzDecoder (dtypes : SpeechTokenizerDTypes := float32SpeechTokenizerDTypes) where
  rvqFirst : RVQDecode (device := device) (dtypes := dtypes) (count := 1)
  rvqRest : RVQDecode (device := device) (dtypes := dtypes) (count := 15)

  preConvWeight : Tensor { shape := #[1024, 512, 3], dtype := dtypes.compute.val, device := device }
  preConvBias : Tensor { shape := #[1024], dtype := dtypes.compute.val, device := device }

  preTransformerInputProj : Tensor { shape := #[512, 1024], dtype := dtypes.compute.val, device := device }
  preTransformerInputBias : Tensor { shape := #[512], dtype := dtypes.compute.val, device := device }
  preTransformerLayers : Vector (DecoderTransformerLayer (device := device) (dtypes := dtypes)) 8
  preTransformerNormWeight : Tensor { shape := #[512], dtype := dtypes.compute.val, device := device }
  preTransformerOutputProj : Tensor { shape := #[1024, 512], dtype := dtypes.compute.val, device := device }
  preTransformerOutputBias : Tensor { shape := #[1024], dtype := dtypes.compute.val, device := device }

  upsample0 : (UpsampleStage (device := device) (dtypes := dtypes))
  upsample1 : (UpsampleStage (device := device) (dtypes := dtypes))

  decoderConv0Weight : Tensor { shape := #[1536, 1024, 7], dtype := dtypes.compute.val, device := device }
  decoderConv0Bias : Tensor { shape := #[1536], dtype := dtypes.compute.val, device := device }

  decoderBlock1 : DecoderBlock (device := device) (dtypes := dtypes) 1536 768 8
  decoderBlock2 : DecoderBlock (device := device) (dtypes := dtypes) 768 384 5
  decoderBlock3 : DecoderBlock (device := device) (dtypes := dtypes) 384 192 4
  decoderBlock4 : DecoderBlock (device := device) (dtypes := dtypes) 192 96 3

  finalSnakeAlpha : Tensor { shape := #[96], dtype := dtypes.compute.val, device := device }
  finalSnakeBeta : Tensor { shape := #[96], dtype := dtypes.compute.val, device := device }
  finalConvWeight : Tensor { shape := #[1, 96, 7], dtype := dtypes.compute.val, device := device }
  finalConvBias : Tensor { shape := #[1], dtype := dtypes.compute.val, device := device }

  outputSampleRate : Static PosNat := ⟨24000⟩
  decodeUpsampleRate : Nat := 1920
  deriving TensorStruct

namespace SpeechTokenizer12HzDecoder

private def codebookPlan (namePrefix : String) : PlanM device (Build (QuantizerCodebook (device := device) (dtypes := dtypes))) := do
  let clusterUsage ← frozenPlan (dtype := dtypes.usage) s!"{namePrefix}.cluster_usage" #[2048]
  let embeddingSum ← frozenPlan (dtype := dtypes.sum) s!"{namePrefix}.embedding_sum" #[2048, 256]
  return return {
    clusterUsage := ← clusterUsage
    embeddingSum := ← embeddingSum }

private def rVQPlan (namePrefix : String) (nCodebooks : Nat) : PlanM device (Build (RVQDecode (device := device) (dtypes := dtypes) (count := nCodebooks))) := do
  let outputProj ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.output_proj.weight" #[512, 256, 1]
  let codebooks ← vector fun (i : Fin nCodebooks) =>
    codebookPlan (device := device) (dtypes := dtypes) s!"{namePrefix}.vq.layers.{i}._codebook"
  return return {
    outputProj := ← outputProj
    codebooks := ← codebooks }

private def transformerLayerPlan (i : Nat) : PlanM device (Build (DecoderTransformerLayer (device := device) (dtypes := dtypes))) := do
  let p := s!"decoder.pre_transformer.layers.{i}"
  let inputLayernormWeight ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.input_layernorm.weight" #[512]
  let qProj ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.self_attn.q_proj.weight" #[1024, 512]
  let kProj ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.self_attn.k_proj.weight" #[1024, 512]
  let vProj ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.self_attn.v_proj.weight" #[1024, 512]
  let oProj ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.self_attn.o_proj.weight" #[512, 1024]
  let selfAttnLayerScale ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.self_attn_layer_scale.scale" #[512]
  let postAttentionLayernormWeight ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.post_attention_layernorm.weight" #[512]
  let gateProj ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.mlp.gate_proj.weight" #[1024, 512]
  let upProj ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.mlp.up_proj.weight" #[1024, 512]
  let downProj ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.mlp.down_proj.weight" #[512, 1024]
  let mlpLayerScale ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.mlp_layer_scale.scale" #[512]
  return return {
    inputLayernormWeight := ← inputLayernormWeight
    qProj := ← qProj
    kProj := ← kProj
    vProj := ← vProj
    oProj := ← oProj
    selfAttnLayerScale := ← selfAttnLayerScale
    postAttentionLayernormWeight := ← postAttentionLayernormWeight
    gateProj := ← gateProj
    upProj := ← upProj
    downProj := ← downProj
    mlpLayerScale := ← mlpLayerScale }

private def upsampleConvNeXtPlan (namePrefix : String) : PlanM device (Build (UpsampleConvNeXtBlock (device := device) (dtypes := dtypes))) := do
  let dwconvWeight ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.dwconv.conv.weight" #[1024, 1, 7]
  let dwconvBias ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.dwconv.conv.bias" #[1024]
  let normWeight ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.norm.weight" #[1024]
  let normBias ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.norm.bias" #[1024]
  let pwconv1Weight ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.pwconv1.weight" #[4096, 1024]
  let pwconv1Bias ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.pwconv1.bias" #[4096]
  let pwconv2Weight ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.pwconv2.weight" #[1024, 4096]
  let pwconv2Bias ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.pwconv2.bias" #[1024]
  let gamma ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.gamma" #[1024]
  return return {
    dwconvWeight := ← dwconvWeight
    dwconvBias := ← dwconvBias
    normWeight := ← normWeight
    normBias := ← normBias
    pwconv1Weight := ← pwconv1Weight
    pwconv1Bias := ← pwconv1Bias
    pwconv2Weight := ← pwconv2Weight
    pwconv2Bias := ← pwconv2Bias
    gamma := ← gamma }

private def upsampleStagePlan (idx : Nat) : PlanM device (Build (UpsampleStage (device := device) (dtypes := dtypes))) := do
  let p := s!"decoder.upsample.{idx}"
  let transConvWeight ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.0.conv.weight" #[1024, 1024, 2]
  let transConvBias ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.0.conv.bias" #[1024]
  let convNeXt ← upsampleConvNeXtPlan s!"{p}.1"
  return return {
    transConvWeight := ← transConvWeight
    transConvBias := ← transConvBias
    convNeXt := ← convNeXt }

private def residualUnitPlan (namePrefix : String) (dim dilation : Nat)
    : PlanM device (Build (DecoderResidualUnit (device := device) (dtypes := dtypes) dim dilation)) := do
  let act1Alpha ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.act1.alpha" #[dim]
  let act1Beta ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.act1.beta" #[dim]
  let conv1Weight ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.conv1.conv.weight" #[dim, dim, 7]
  let conv1Bias ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.conv1.conv.bias" #[dim]
  let act2Alpha ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.act2.alpha" #[dim]
  let act2Beta ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.act2.beta" #[dim]
  let conv2Weight ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.conv2.conv.weight" #[dim, dim, 1]
  let conv2Bias ← frozenPlan (dtype := dtypes.compute.val) s!"{namePrefix}.conv2.conv.bias" #[dim]
  return return {
    act1Alpha := ← act1Alpha
    act1Beta := ← act1Beta
    conv1Weight := ← conv1Weight
    conv1Bias := ← conv1Bias
    act2Alpha := ← act2Alpha
    act2Beta := ← act2Beta
    conv2Weight := ← conv2Weight
    conv2Bias := ← conv2Bias }

private def decoderBlockPlan
    (idx : Nat)
    (inDim outDim upRate : Nat)
    : PlanM device (Build (DecoderBlock (device := device) (dtypes := dtypes) inDim outDim upRate)) := do
  let p := s!"decoder.decoder.{idx}.block"
  let snakeAlpha ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.0.alpha" #[inDim]
  let snakeBeta ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.0.beta" #[inDim]
  let transWeight ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.1.conv.weight" #[inDim, outDim, 2 * upRate]
  let transBias ← frozenPlan (dtype := dtypes.compute.val) s!"{p}.1.conv.bias" #[outDim]
  let res1 ← residualUnitPlan s!"{p}.2" outDim 1
  let res2 ← residualUnitPlan s!"{p}.3" outDim 3
  let res3 ← residualUnitPlan s!"{p}.4" outDim 9
  return return {
    snakeAlpha := ← snakeAlpha
    snakeBeta := ← snakeBeta
    transWeight := ← transWeight
    transBias := ← transBias
    res1 := ← res1
    res2 := ← res2
    res3 := ← res3 }

/-- The decoder, reporting `outputSampleRate` and `decodeUpsampleRate`. -/
private def plan (outputSampleRate : PosNat) (decodeUpsampleRate : Nat) :
    PlanM device (Build (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes))) := do
  let rvqFirst ← rVQPlan "decoder.quantizer.rvq_first" 1
  let rvqRest ← rVQPlan "decoder.quantizer.rvq_rest" 15
  let preConvWeight ← frozenPlan (dtype := dtypes.compute.val) "decoder.pre_conv.conv.weight" #[1024, 512, 3]
  let preConvBias ← frozenPlan (dtype := dtypes.compute.val) "decoder.pre_conv.conv.bias" #[1024]
  let preTransformerInputProj ← frozenPlan (dtype := dtypes.compute.val) "decoder.pre_transformer.input_proj.weight" #[512, 1024]
  let preTransformerInputBias ← frozenPlan (dtype := dtypes.compute.val) "decoder.pre_transformer.input_proj.bias" #[512]
  let preTransformerLayers ← vector fun (i : Fin 8) => transformerLayerPlan (dtypes := dtypes) i
  let preTransformerNormWeight ← frozenPlan (dtype := dtypes.compute.val) "decoder.pre_transformer.norm.weight" #[512]
  let preTransformerOutputProj ← frozenPlan (dtype := dtypes.compute.val) "decoder.pre_transformer.output_proj.weight" #[1024, 512]
  let preTransformerOutputBias ← frozenPlan (dtype := dtypes.compute.val) "decoder.pre_transformer.output_proj.bias" #[1024]
  let upsample0 ← upsampleStagePlan 0
  let upsample1 ← upsampleStagePlan 1
  let decoderConv0Weight ← frozenPlan (dtype := dtypes.compute.val) "decoder.decoder.0.conv.weight" #[1536, 1024, 7]
  let decoderConv0Bias ← frozenPlan (dtype := dtypes.compute.val) "decoder.decoder.0.conv.bias" #[1536]
  let decoderBlock1 ← decoderBlockPlan 1 1536 768 8
  let decoderBlock2 ← decoderBlockPlan 2 768 384 5
  let decoderBlock3 ← decoderBlockPlan 3 384 192 4
  let decoderBlock4 ← decoderBlockPlan 4 192 96 3
  let finalSnakeAlpha ← frozenPlan (dtype := dtypes.compute.val) "decoder.decoder.5.alpha" #[96]
  let finalSnakeBeta ← frozenPlan (dtype := dtypes.compute.val) "decoder.decoder.5.beta" #[96]
  let finalConvWeight ← frozenPlan (dtype := dtypes.compute.val) "decoder.decoder.6.conv.weight" #[1, 96, 7]
  let finalConvBias ← frozenPlan (dtype := dtypes.compute.val) "decoder.decoder.6.conv.bias" #[1]
  return return {
    rvqFirst := ← rvqFirst
    rvqRest := ← rvqRest
    preConvWeight := ← preConvWeight
    preConvBias := ← preConvBias
    preTransformerInputProj := ← preTransformerInputProj
    preTransformerInputBias := ← preTransformerInputBias
    preTransformerLayers := ← preTransformerLayers
    preTransformerNormWeight := ← preTransformerNormWeight
    preTransformerOutputProj := ← preTransformerOutputProj
    preTransformerOutputBias := ← preTransformerOutputBias
    upsample0 := ← upsample0
    upsample1 := ← upsample1
    decoderConv0Weight := ← decoderConv0Weight
    decoderConv0Bias := ← decoderConv0Bias
    decoderBlock1 := ← decoderBlock1
    decoderBlock2 := ← decoderBlock2
    decoderBlock3 := ← decoderBlock3
    decoderBlock4 := ← decoderBlock4
    finalSnakeAlpha := ← finalSnakeAlpha
    finalSnakeBeta := ← finalSnakeBeta
    finalConvWeight := ← finalConvWeight
    finalConvBias := ← finalConvBias
    outputSampleRate := ⟨outputSampleRate⟩
    decodeUpsampleRate }

/-- Load decoder weights from `speech_tokenizer` directory. -/
def loadFromDir (speechTokenizerDir : System.FilePath) (device : Device := Device.CPU) : IO (Σ dtypes : SpeechTokenizerDTypes, SpeechTokenizer12HzDecoder (device := device) dtypes) := do
  let cfg ← SpeechTokenizer12HzConfig.loadFromFile (speechTokenizerDir / "config.json")
  let src ← Source.open (speechTokenizerDir / "model.safetensors")
  let dtypes ← SpeechTokenizerDTypes.load src "decoder.pre_conv.conv.weight"
    "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"
    "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"
  pure ⟨dtypes, ← execute src device (plan (dtypes := dtypes) cfg.outputSampleRate cfg.decodeUpsampleRate)⟩

private def decodeCodebook {batch frames : Nat}
    (cb : (QuantizerCodebook (device := device) (dtypes := dtypes)))
    (codes : Indices #[batch, frames] 2048 device) : Tensor { shape := #[batch, 256, frames], dtype := dtypes.compute.val, device := device } :=
  let usage : Tensor { shape := #[2048], dtype := dtypes.usage, device := device } := clampMin1d cb.clusterUsage 1e-5
  let usage2d : Tensor { shape := #[2048, 256], dtype := dtypes.usage, device := device } := Tensor.broadcastTo (Tensor.reshape usage #[2048, 1]) #[2048, 256]
  let embedding : Tensor { shape := #[2048, 256], dtype := dtypes.compute.val, device := device } := dtypes.divideCodebook cb.embeddingSum usage2d
  let q : Tensor { shape := #[batch, frames, 256], dtype := dtypes.compute.val, device := device } := Tensor.embedding codes embedding
  Tensor.reshape (Tensor.transpose q 1 2) #[batch, 256, frames]

private def decodeRVQSlice {batch groups frames count : Nat}
    (rvq : RVQDecode (device := device) (dtypes := dtypes) (count := count))
    (codes : Indices #[batch, groups, frames] 2048 device)
    (start : Nat) (hf : 0 < frames) (hfit : start + count ≤ groups := by omega)
    : Tensor { shape := #[batch, 512, frames], dtype := dtypes.compute.val, device := device } :=
  Id.run do
    let mut quantized : Tensor { shape := #[batch, 256, frames], dtype := dtypes.compute.val, device := device } := Tensor.castLike rvq.outputProj (Tensor.zeros #[batch, 256, frames] false device)
    for h : k in [:count] do
      let code3 : Indices #[batch, 1, frames] 2048 device :=
        Indices.slice codes 1 (start + k) 1 (_bounds := by have := h.upper; simp at this ⊢; omega)
      let code2 : Indices #[batch, frames] 2048 device := Indices.reshape code3 #[batch, frames]
      let q := decodeCodebook (rvq.codebooks.get ⟨k, by have := h.upper; simpa using this⟩) code2
      quantized := Tensor.add quantized q
    let out : Tensor { shape := #[batch, 512, frames], dtype := dtypes.compute.val, device := device } :=
      Tensor.reshape (Tensor.conv1d quantized rvq.outputProj 1 0 1) #[batch, 512, frames]
        (by simp [Shape.convLength, Nat.sub_add_cancel hf])
    out

private def decodeSplitRVQ {batch frames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (codes : Indices #[batch, 16, frames] 2048 device) (hf : 0 < frames) :
    Tensor { shape := #[batch, 512, frames], dtype := dtypes.compute.val, device := device } :=
  let first := decodeRVQSlice m.rvqFirst codes 0 hf
  let rest := decodeRVQSlice m.rvqRest codes 1 hf
  Tensor.add first rest

private def causalConv1d {batch inC outC frames kernel : Nat} [NeZero inC] [NeZero outC]
    (x : Tensor { shape := #[batch, inC, frames], dtype := dtypes.compute.val, device := device })
    (hf : 0 < frames)
    (weight : Tensor { shape := #[outC, inC, kernel], dtype := dtypes.compute.val, device := device })
    (bias : Tensor { shape := #[outC], dtype := dtypes.compute.val, device := device })
    (dilation : Nat := 1)
    (hConv : 0 < kernel ∧ 0 < dilation := by decide)
    : Tensor { shape := #[batch, outC, frames], dtype := dtypes.compute.val, device := device } :=
  let leftPad : Nat := dilation * (kernel - 1)
  let left : Tensor { shape := #[batch, inC, leftPad], dtype := dtypes.compute.val, device := device } := Tensor.castLike x (Tensor.zeros #[batch, inC, leftPad] false x.device)
  let xPad : Tensor { shape := #[batch, inC, frames + leftPad], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (Tensor.cat left x 2) #[batch, inC, frames + leftPad] (by simp [Nat.add_comm])
  let y0 : Tensor { shape := #[batch, outC, frames], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (Tensor.conv1d xPad weight 1 0 dilation
        ⟨by omega, by decide, hConv.2, hConv.1, by simp only [leftPad]; omega⟩) #[batch, outC, frames]
      (by simp only [leftPad, Shape.convLength]; congr 2; simp; omega)
  addBias3d y0 bias

private def causalDepthwiseConv1d {batch channels frames : Nat} [NeZero channels]
    (x : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device })
    (hf : 0 < frames)
    (weight : Tensor { shape := #[channels, 1, 7], dtype := dtypes.compute.val, device := device })
    (bias : Tensor { shape := #[channels], dtype := dtypes.compute.val, device := device })
    (hc : 0 < channels := by decide)
    : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } :=
  let left : Tensor { shape := #[batch, channels, 6], dtype := dtypes.compute.val, device := device } := Tensor.castLike x (Tensor.zeros #[batch, channels, 6] false x.device)
  let xPad : Tensor { shape := #[batch, channels, frames + 6], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (Tensor.cat left x 2) #[batch, channels, frames + 6] (by simp [Nat.add_comm])
  let y : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (Tensor.conv1dGroups xPad weight bias 1 0 1 channels (by conv_valid)
        ⟨hc, (Nat.one_mul _).symm, Nat.dvd_refl _⟩) #[batch, channels, frames]
      (by simp [Shape.convLength, Nat.sub_add_cancel hf])
  y

private def causalTransConv1d {batch inC outC frames kernel stride rightPad : Nat} [NeZero inC] [NeZero outC]
    (x : Tensor { shape := #[batch, inC, frames], dtype := dtypes.compute.val, device := device })
    (hValid : 0 < kernel ∧ 0 < stride ∧ 0 < frames)
    (weight : Tensor { shape := #[inC, outC, kernel], dtype := dtypes.compute.val, device := device })
    (bias : Tensor { shape := #[outC], dtype := dtypes.compute.val, device := device })
    : Tensor { shape := #[batch, outC, ((frames - 1) * stride + kernel) - rightPad], dtype := dtypes.compute.val, device := device } :=
  let outLen : Nat := (frames - 1) * stride + kernel
  let y0 : Tensor { shape := #[batch, outC, outLen], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (Tensor.convTranspose1d x weight bias stride 0 0 1
        ⟨hValid.2.1, by decide, hValid.1, hValid.2.2, Or.inl hValid.2.1, by omega⟩) #[batch, outC, outLen]
      (by simp only [outLen]; simp [Shape.convTransposeLength, Nat.add_assoc, Nat.sub_add_cancel hValid.1])
  Tensor.slice y0 2 0 (outLen - rightPad)

private def snakeBeta {batch channels frames : Nat}
    (x : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device })
    (alpha : Tensor { shape := #[channels], dtype := dtypes.compute.val, device := device })
    (beta : Tensor { shape := #[channels], dtype := dtypes.compute.val, device := device }) : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } :=
  let alphaE : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } :=
    Tensor.broadcastTo (Tensor.reshape (Tensor.exp alpha) #[1, channels, 1]) #[batch, channels, frames]
  let betaE : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } :=
    Tensor.broadcastTo (Tensor.reshape (Tensor.exp beta) #[1, channels, 1]) #[batch, channels, frames]
  let sin2 : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } :=
    let z := Tensor.sin (Tensor.mul x alphaE)
    Tensor.mul z z
  let eps : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } := Tensor.castLike x (Tensor.full #[batch, channels, frames] 0.000000001 false x.device)
  let denom := Tensor.add betaE eps
  let invDenom : Tensor { shape := #[batch, channels, frames], dtype := dtypes.compute.val, device := device } := by simpa using (Tensor.div (Tensor.castLike x (Tensor.ones #[batch, channels, frames] false x.device)) denom)
  Tensor.add x (Tensor.mul invDenom sin2)

private def forwardConvNeXt {batch frames : Nat}
    (blk : (UpsampleConvNeXtBlock (device := device) (dtypes := dtypes)))
    (x : Tensor { shape := #[batch, 1024, frames], dtype := dtypes.compute.val, device := device })
    (hf : 0 < frames) : Tensor { shape := #[batch, 1024, frames], dtype := dtypes.compute.val, device := device } :=
  let residual := x
  let h0 := causalDepthwiseConv1d x hf blk.dwconvWeight blk.dwconvBias
  let h1 : Tensor { shape := #[batch, frames, 1024], dtype := dtypes.compute.val, device := device } := Tensor.reshape (Tensor.transpose h0 1 2) #[batch, frames, 1024]
  let h2 : Tensor { shape := #[batch, frames, 1024], dtype := dtypes.compute.val, device := device } := Tensor.layerNorm h1 blk.normWeight blk.normBias 1e-6
  let h3 : Tensor { shape := #[batch, frames, 4096], dtype := dtypes.compute.val, device := device } := Tensor.affine3d h2 blk.pwconv1Weight blk.pwconv1Bias
  let h4 : Tensor { shape := #[batch, frames, 4096], dtype := dtypes.compute.val, device := device } := Tensor.gelu h3
  let h5 : Tensor { shape := #[batch, frames, 1024], dtype := dtypes.compute.val, device := device } := Tensor.affine3d h4 blk.pwconv2Weight blk.pwconv2Bias
  let h6 : Tensor { shape := #[batch, frames, 1024], dtype := dtypes.compute.val, device := device } := scale3d h5 blk.gamma
  let h7 : Tensor { shape := #[batch, 1024, frames], dtype := dtypes.compute.val, device := device } := Tensor.reshape (Tensor.transpose h6 1 2) #[batch, 1024, frames]
  Tensor.add residual h7

private def forwardAttention {batch seq : Nat}
    (layer : (DecoderTransformerLayer (device := device) (dtypes := dtypes)))
    (x : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device })
    (cos sin : Tensor { shape := #[seq, 32], dtype := .Float32, device := device }) : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device } :=
  let q0 : Tensor { shape := #[batch, seq, 1024], dtype := dtypes.compute.val, device := device } := Tensor.linear3d x layer.qProj
  let k0 : Tensor { shape := #[batch, seq, 1024], dtype := dtypes.compute.val, device := device } := Tensor.linear3d x layer.kProj
  let v0 : Tensor { shape := #[batch, seq, 1024], dtype := dtypes.compute.val, device := device } := Tensor.linear3d x layer.vProj

  let q : Tensor { shape := #[batch, seq, 16, 64], dtype := dtypes.compute.val, device := device } := Tensor.reshape q0 #[batch, seq, 16, 64]
  let k : Tensor { shape := #[batch, seq, 16, 64], dtype := dtypes.compute.val, device := device } := Tensor.reshape k0 #[batch, seq, 16, 64]
  let v : Tensor { shape := #[batch, seq, 16, 64], dtype := dtypes.compute.val, device := device } := Tensor.reshape v0 #[batch, seq, 16, 64]

  let q := Tensor.applyRotary (half := 32) q cos sin
  let k := Tensor.applyRotary (half := 32) k cos sin

  let qh : Tensor { shape := #[batch, 16, seq, 64], dtype := dtypes.compute.val, device := device } := Tensor.splitHeads q
  let kh : Tensor { shape := #[batch, 16, seq, 64], dtype := dtypes.compute.val, device := device } := Tensor.splitHeads k
  let vh : Tensor { shape := #[batch, 16, seq, 64], dtype := dtypes.compute.val, device := device } := Tensor.splitHeads v

  let attn : Tensor { shape := #[batch, 16, seq, 64], dtype := dtypes.compute.val, device := device } :=
    Tensor.attentionWindow qh kh vh 72
  let attn : Tensor { shape := #[batch, seq, 16, 64], dtype := dtypes.compute.val, device := device } := Tensor.joinHeads attn
  let attn : Tensor { shape := #[batch, seq, 1024], dtype := dtypes.compute.val, device := device } := Tensor.reshape attn #[batch, seq, 1024]
  Tensor.linear3d attn layer.oProj

private def forwardTransformerLayer {batch seq : Nat}
    (layer : (DecoderTransformerLayer (device := device) (dtypes := dtypes)))
    (x : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device })
    (cos sin : Tensor { shape := #[seq, 32], dtype := .Float32, device := device })
    : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device } :=
  let residual1 := x
  let norm1 : RMSNorm (device := device) 512 dtypes.compute.val := { weight := layer.inputLayernormWeight, eps := ⟨1e-5⟩ }
  let h1 : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device } := norm1.forward3d x
  let h2 : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device } := forwardAttention layer h1 cos sin
  let h3 : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device } := Tensor.add residual1 (scale3d h2 layer.selfAttnLayerScale)

  let residual2 := h3
  let norm2 : RMSNorm (device := device) 512 dtypes.compute.val := { weight := layer.postAttentionLayernormWeight, eps := ⟨1e-5⟩ }
  let h4 : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device } := norm2.forward3d h3
  let gate : Tensor { shape := #[batch, seq, 1024], dtype := dtypes.compute.val, device := device } := Tensor.linear3d h4 layer.gateProj
  let up : Tensor { shape := #[batch, seq, 1024], dtype := dtypes.compute.val, device := device } := Tensor.linear3d h4 layer.upProj
  let mlpIn : Tensor { shape := #[batch, seq, 1024], dtype := dtypes.compute.val, device := device } := Tensor.mul (Tensor.silu gate) up
  let mlpOut : Tensor { shape := #[batch, seq, 512], dtype := dtypes.compute.val, device := device } := Tensor.linear3d mlpIn layer.downProj
  Tensor.add residual2 (scale3d mlpOut layer.mlpLayerScale)

private def forwardPreTransformer {batch frames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (x : Tensor { shape := #[batch, 1024, frames], dtype := dtypes.compute.val, device := device }) : Tensor { shape := #[batch, 1024, frames], dtype := dtypes.compute.val, device := device } :=
  Id.run do
    let x0 : Tensor { shape := #[batch, frames, 1024], dtype := dtypes.compute.val, device := device } := Tensor.reshape (Tensor.transpose x 1 2) #[batch, frames, 1024]
    let mut h : Tensor { shape := #[batch, frames, 512], dtype := dtypes.compute.val, device := device } := Tensor.affine3d x0 m.preTransformerInputProj m.preTransformerInputBias
    let (cos0, sin0) := Tensor.rotaryFreqs frames 32 10000.0
    let cos : Tensor { shape := #[frames, 32], dtype := .Float32, device := device } := cos0.to h.device
    let sin : Tensor { shape := #[frames, 32], dtype := .Float32, device := device } := sin0.to h.device
    for layer in m.preTransformerLayers do
      h := forwardTransformerLayer layer h cos sin
    let norm : RMSNorm (device := device) 512 dtypes.compute.val := { weight := m.preTransformerNormWeight, eps := ⟨1e-5⟩ }
    let hNorm : Tensor { shape := #[batch, frames, 512], dtype := dtypes.compute.val, device := device } := norm.forward3d h
    let hOut : Tensor { shape := #[batch, frames, 1024], dtype := dtypes.compute.val, device := device } := Tensor.affine3d hNorm m.preTransformerOutputProj m.preTransformerOutputBias
    Tensor.reshape (Tensor.transpose hOut 1 2) #[batch, 1024, frames]

private def forwardResidualUnit {batch frames dim dilation : Nat} [NeZero dim]
    (u : DecoderResidualUnit (device := device) (dtypes := dtypes) dim dilation)
    (x : Tensor { shape := #[batch, dim, frames], dtype := dtypes.compute.val, device := device })
    (hf : 0 < frames) (hd : 0 < dilation := by decide) :
    Tensor { shape := #[batch, dim, frames], dtype := dtypes.compute.val, device := device } :=
  let residual := x
  let h1 := snakeBeta x u.act1Alpha u.act1Beta
  let h2 := causalConv1d h1 hf u.conv1Weight u.conv1Bias dilation ⟨by decide, hd⟩
  let h3 := snakeBeta h2 u.act2Alpha u.act2Beta
  let h4 := causalConv1d h3 hf u.conv2Weight u.conv2Bias
  Tensor.add residual h4

private def forwardDecoderBlock {batch frames inDim outDim upRate : Nat} [NeZero inDim] [NeZero outDim]
    (blk : DecoderBlock (device := device) (dtypes := dtypes) inDim outDim upRate)
    (x : Tensor { shape := #[batch, inDim, frames], dtype := dtypes.compute.val, device := device })
    (hf : 0 < frames) (hu : 0 < upRate) : Tensor { shape := #[batch, outDim, frames * upRate], dtype := dtypes.compute.val, device := device } :=
  let h0 := snakeBeta x blk.snakeAlpha blk.snakeBeta
  let h1 : Tensor { shape := #[batch, outDim, frames * upRate], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (causalTransConv1d (batch := batch) (inC := inDim) (outC := outDim)
      (frames := frames) (kernel := 2 * upRate) (stride := upRate) (rightPad := upRate)
      h0 ⟨by omega, hu, hf⟩ blk.transWeight blk.transBias) #[batch, outDim, frames * upRate]
      (by congr 2; obtain ⟨g, rfl⟩ : ∃ g, frames = g + 1 := ⟨frames - 1, by omega⟩; simp [Nat.add_mul]; omega)
  have hOut : 0 < frames * upRate := Nat.mul_pos hf hu
  let h2 := forwardResidualUnit blk.res1 h1 hOut
  let h3 := forwardResidualUnit blk.res2 h2 hOut
  forwardResidualUnit blk.res3 h3 hOut

private def forwardUpsampleStage {batch frames : Nat}
    (stage : (UpsampleStage (device := device) (dtypes := dtypes)))
    (x : Tensor { shape := #[batch, 1024, frames], dtype := dtypes.compute.val, device := device })
    (hf : 0 < frames) : Tensor { shape := #[batch, 1024, frames * 2], dtype := dtypes.compute.val, device := device } :=
  let h0 : Tensor { shape := #[batch, 1024, frames * 2], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (causalTransConv1d (batch := batch) (inC := 1024) (outC := 1024)
      (frames := frames) (kernel := 2) (stride := 2) (rightPad := 0)
      x ⟨by decide, by decide, hf⟩ stage.transConvWeight stage.transConvBias) #[batch, 1024, frames * 2]
      (by simp; rw [show (frames - 1) * 2 + 2 = frames * 2 by omega])
  forwardConvNeXt stage.convNeXt h0 (by omega)

/-- Decode quantizer codes `[batch, 16, frames]` to waveform `[batch, 1, frames*1920]`. -/
def decode {batch frames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (codes : Indices #[batch, 16, frames] 2048 device)
    (hf : 0 < frames) : Tensor { shape := #[batch, 1, frames * 1920], dtype := dtypes.compute.val, device := device } :=
  let q : Tensor { shape := #[batch, 512, frames], dtype := dtypes.compute.val, device := device } := decodeSplitRVQ m codes hf
  let h0 : Tensor { shape := #[batch, 1024, frames], dtype := dtypes.compute.val, device := device } := causalConv1d q hf m.preConvWeight m.preConvBias
  let h1 : Tensor { shape := #[batch, 1024, frames], dtype := dtypes.compute.val, device := device } := forwardPreTransformer m h0

  let u0 : Tensor { shape := #[batch, 1024, frames * 2], dtype := dtypes.compute.val, device := device } := forwardUpsampleStage m.upsample0 h1 hf
  let u1 : Tensor { shape := #[batch, 1024, frames * 4], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (forwardUpsampleStage m.upsample1 u0 (by omega)) #[batch, 1024, frames * 4] (by simp [Nat.mul_assoc])

  let d0 : Tensor { shape := #[batch, 1536, frames * 4], dtype := dtypes.compute.val, device := device } := causalConv1d u1 (by omega) m.decoderConv0Weight m.decoderConv0Bias
  let d1 : Tensor { shape := #[batch, 768, frames * 32], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (forwardDecoderBlock m.decoderBlock1 d0 (by omega) (by decide)) #[batch, 768, frames * 32] (by simp [Nat.mul_assoc])
  let d2 : Tensor { shape := #[batch, 384, frames * 160], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (forwardDecoderBlock m.decoderBlock2 d1 (by omega) (by decide)) #[batch, 384, frames * 160] (by simp [Nat.mul_assoc])
  let d3 : Tensor { shape := #[batch, 192, frames * 640], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (forwardDecoderBlock m.decoderBlock3 d2 (by omega) (by decide)) #[batch, 192, frames * 640] (by simp [Nat.mul_assoc])
  let d4 : Tensor { shape := #[batch, 96, frames * 1920], dtype := dtypes.compute.val, device := device } :=
    Tensor.reshape (forwardDecoderBlock m.decoderBlock4 d3 (by omega) (by decide)) #[batch, 96, frames * 1920] (by simp [Nat.mul_assoc])

  let f0 : Tensor { shape := #[batch, 96, frames * 1920], dtype := dtypes.compute.val, device := device } := snakeBeta d4 m.finalSnakeAlpha m.finalSnakeBeta
  let f1 : Tensor { shape := #[batch, 1, frames * 1920], dtype := dtypes.compute.val, device := device } := causalConv1d f0 (by omega) m.finalConvWeight m.finalConvBias
  clampWave f1

/-- Chunked decoder for long-form/streaming inference.
    Mirrors upstream chunk strategy:
    - decode chunks of `chunkSize` codec frames
    - prepend up to `leftContextSize` previous frames for continuity
    - drop context samples from each chunk output before concatenation -/
def decodeChunked {batch frames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (codes : Indices #[batch, 16, frames] 2048 device)
    (chunkSize : Nat := 300)
    (leftContextSize : Nat := 25)
    : Tensor { shape := #[batch, 1, frames * 1920], dtype := dtypes.compute.val, device := device } :=
  if hZero : frames = 0 then
    Tensor.reshape (Tensor.castLike m.finalConvWeight (Tensor.zeros #[batch, 1, 0] false device)) #[batch, 1, frames * 1920]
      (by simp [hZero])
  else
    Id.run do
      let chunkSize := if chunkSize == 0 then 1 else chunkSize
      let mut start : Nat := 0
      -- Each decoded chunk, without its left context, is written at its offset.
      let mut out : Tensor { shape := #[batch, 1, frames * 1920], dtype := dtypes.compute.val, device := device } :=
        Tensor.castLike m.finalConvWeight (Tensor.zeros #[batch, 1, frames * 1920] false device)
      while start < frames do
        if hStart : start < frames then
          let remaining := frames - start
          let curChunk := if remaining < chunkSize then remaining else chunkSize
          let context := if start < leftContextSize then start else leftContextSize
          let chunkStart := start - context
          let chunkFrames := context + curChunk
          let codesChunk : Indices #[batch, 16, chunkFrames] 2048 device := Indices.slice codes 2 chunkStart chunkFrames
            (_bounds := by simp only [chunkFrames, chunkStart, context, curChunk, remaining]; split <;> split <;> simp <;> omega)
          -- `start < frames` and `chunkSize > 0` make the chunk nonempty.
          if hChunk : 0 < chunkFrames then
            let wavChunk : Tensor { shape := #[batch, 1, chunkFrames * 1920], dtype := dtypes.compute.val, device := device } := decode m codesChunk hChunk
            let keepStart : Nat := context * 1920
            let keepSamples : Nat := curChunk * 1920
            let wavKeep : Tensor { shape := #[batch, 1, keepSamples], dtype := dtypes.compute.val, device := device } := Tensor.slice wavChunk 2 keepStart keepSamples
            have hFit : start + curChunk ≤ frames := by
              simp only [curChunk, remaining]; split <;> omega
            out := Tensor.sliceScatter out 2 (start * 1920) wavKeep
              (_bound := by simp only [keepSamples]; simp; rw [← Nat.add_mul]; exact Nat.mul_le_mul_right _ hFit)
            start := start + curChunk
          else
            start := frames
        else
          break
      out

/-- Streaming decoder state for incremental 12Hz codec-frame ingestion. -/
structure DecodeStreamState (batch : Nat) where
  totalFrames : Nat := 0
  codesDyn : Indices #[batch, 16, totalFrames] 2048 device
  emittedFrames : Nat := 0
  chunkSize : Nat := 1
  leftContextSize : Nat := 25

/-- Initialize an empty incremental decoder state. -/
def initDecodeStreamState {batch : Nat}
    (chunkSize : Nat := 1)
    (leftContextSize : Nat := 25)
    (device : Device := Device.CPU)
    : DecodeStreamState (device := device) batch :=
  let emptyCodes : Indices #[batch, 16, 0] 2048 device := Indices.full #[batch, 16, 0] (0 : Fin 2048) device
  {
    codesDyn := emptyCodes
    totalFrames := 0
    emittedFrames := 0
    chunkSize := if chunkSize == 0 then 1 else chunkSize
    leftContextSize
  }

private def decodeOneStreamingChunk {batch : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (st : DecodeStreamState (device := device) batch)
    (force : Bool := false)
    : DecodeStreamState (device := device) batch × Option (Sigma fun samples => Tensor { shape := #[batch, 1, samples], dtype := dtypes.compute.val, device := device }) :=
  let remaining := st.totalFrames - st.emittedFrames
  if hRem : remaining = 0 then
    (st, none)
  else if !force && remaining < st.chunkSize then
    (st, none)
  else
    let curChunk := if remaining < st.chunkSize then remaining else st.chunkSize
    let start := st.emittedFrames
    let context := if start < st.leftContextSize then start else st.leftContextSize
    let chunkStart := start - context
    let chunkFrames := context + curChunk
    let allCodes : Indices #[batch, 16, st.totalFrames] 2048 device := Indices.reshape st.codesDyn #[batch, 16, st.totalFrames]
    let codesChunk : Indices #[batch, 16, chunkFrames] 2048 device := Indices.slice allCodes 2 chunkStart chunkFrames
      (_bounds := by simp only [chunkFrames, chunkStart, context, curChunk, start, remaining] at hRem ⊢; split <;> split <;> simp <;> omega)
    if hChunk : 0 < chunkFrames then
      let wavChunk : Tensor { shape := #[batch, 1, chunkFrames * 1920], dtype := dtypes.compute.val, device := device } := decode m codesChunk hChunk
      let keepStart : Nat := context * 1920
      let keepSamples : Nat := curChunk * 1920
      let wavKeep : Tensor { shape := #[batch, 1, keepSamples], dtype := dtypes.compute.val, device := device } := Tensor.slice wavChunk 2 keepStart keepSamples
      let st' := { st with emittedFrames := st.emittedFrames + curChunk }
      (st', some ⟨keepSamples, wavKeep⟩)
    else
      (st, none)

/-- Push new codec frames into decoder state and emit all ready waveform chunks.
    `newCodes` has shape `[batch, 16, newFrames]`. -/
def pushDecodeStream {batch newFrames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (st : DecodeStreamState (device := device) batch)
    (newCodes : Indices #[batch, 16, newFrames] 2048 device)
    : DecodeStreamState (device := device) batch × Array (Sigma fun samples => Tensor { shape := #[batch, 1, samples], dtype := dtypes.compute.val, device := device }) :=
  Id.run do
    let curCodes : Indices #[batch, 16, st.totalFrames] 2048 device := Indices.reshape st.codesDyn #[batch, 16, st.totalFrames]
    let allCodes : Indices #[batch, 16, st.totalFrames + newFrames] 2048 device := Indices.cat curCodes newCodes 2
    let mut st : DecodeStreamState (device := device) batch := {
      st with
      codesDyn := allCodes
      totalFrames := st.totalFrames + newFrames
    }
    let mut out : Array (Sigma fun samples => Tensor { shape := #[batch, 1, samples], dtype := dtypes.compute.val, device := device }) := #[]
    let mut done := false
    while !done do
      let (stNext, chunk?) := decodeOneStreamingChunk m st false
      st := stNext
      match chunk? with
      | some chunk => out := out.push chunk
      | none => done := true
    (st, out)

/-- Flush remaining pending frames from a decode stream. -/
def flushDecodeStream {batch : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (st : DecodeStreamState (device := device) batch)
    : DecodeStreamState (device := device) batch × Array (Sigma fun samples => Tensor { shape := #[batch, 1, samples], dtype := dtypes.compute.val, device := device }) :=
  Id.run do
    let mut st := st
    let mut out : Array (Sigma fun samples => Tensor { shape := #[batch, 1, samples], dtype := dtypes.compute.val, device := device }) := #[]
    let mut done := false
    while !done do
      let (stNext, chunk?) := decodeOneStreamingChunk m st true
      st := stNext
      match chunk? with
      | some chunk => out := out.push chunk
      | none => done := true
    (st, out)

/-- Convenience decode for frame-major codec tensor `[frames, 16]`. -/
def decodeFrameMajor {frames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (codes : Indices #[frames, 16] 2048 device)
    (hf : 0 < frames) : Tensor { shape := #[1, 1, frames * 1920], dtype := dtypes.compute.val, device := device } :=
  let c0 : Indices #[1, frames, 16] 2048 device := Indices.reshape codes #[1, frames, 16]
  let c1 : Indices #[1, 16, frames] 2048 device := Indices.reshape (Indices.transpose c0 1 2) #[1, 16, frames]
  decode m c1 hf

/-- Chunked convenience decode for frame-major codec tensor `[frames, 16]`. -/
def decodeFrameMajorChunked {frames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (codes : Indices #[frames, 16] 2048 device)
    (chunkSize : Nat := 300)
    (leftContextSize : Nat := 25)
    : Tensor { shape := #[1, 1, frames * 1920], dtype := dtypes.compute.val, device := device } :=
  let c0 : Indices #[1, frames, 16] 2048 device := Indices.reshape codes #[1, frames, 16]
  let c1 : Indices #[1, 16, frames] 2048 device := Indices.reshape (Indices.transpose c0 1 2) #[1, 16, frames]
  decodeChunked m c1 chunkSize leftContextSize

/-- Decode `[frames,16]` codec tensor and write mono WAV. -/
def decodeFrameMajorToWav {frames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (codes : Indices #[frames, 16] 2048 device)
    (wavPath : System.FilePath)
    : IO Unit := do
  let ⟨hf⟩ ← if hf : 0 < frames then pure (PLift.up hf) else
    throw <| IO.userError "speech decoder requires at least one codec frame"
  let wav : Tensor { shape := #[1, 1, frames * 1920], dtype := dtypes.compute.val, device := device } := decodeFrameMajor m codes hf
  Tensor.saveWav wav wavPath m.outputSampleRate.val

/-- Chunked decode `[frames,16]` codec tensor and write mono WAV. -/
def decodeFrameMajorChunkedToWav {frames : Nat}
    (m : (SpeechTokenizer12HzDecoder (device := device) (dtypes := dtypes)))
    (codes : Indices #[frames, 16] 2048 device)
    (wavPath : System.FilePath)
    (chunkSize : Nat := 300)
    (leftContextSize : Nat := 25)
    : IO Unit := do
  let wav : Tensor { shape := #[1, 1, frames * 1920], dtype := dtypes.compute.val, device := device } := decodeFrameMajorChunked m codes chunkSize leftContextSize
  Tensor.saveWav wav wavPath m.outputSampleRate.val

end SpeechTokenizer12HzDecoder

end Tyr.Qwen3TTS
