/-
  Tyr/Model/Whisper/ConfigIO.lean

  HuggingFace `config.json` loader for Whisper.
-/
import Tyr.Model.Whisper.Config
import Tyr.IO.ConfigJson
import Tyr.Lib.Tokenizer.ConfigJson
open Tyr.Tokenizer

namespace Tyr.Whisper

open Lean ConfigJson

namespace WhisperConfig

def loadFromJson (root : Json) (defaults : WhisperConfig := {}) : Except String WhisperConfig := do
  let numMelBins ← fieldD? root "num_mel_bins" defaults.numMelBins
  let dModel ← fieldD? root "d_model" defaults.dModel
  let encoderAttentionHeads ← fieldD? root "encoder_attention_heads" defaults.encoderAttentionHeads
  let decoderAttentionHeads ← fieldD? root "decoder_attention_heads" defaults.decoderAttentionHeads
  let ⟨hEnc⟩ ← if h : encoderAttentionHeads.val ∣ dModel.val then pure (PLift.up h) else
    throw s!"Invalid Whisper config: encoder_attention_heads={encoderAttentionHeads.val} must divide d_model={dModel.val}"
  let ⟨hDec⟩ ← if h : decoderAttentionHeads.val ∣ dModel.val then pure (PLift.up h) else
    throw s!"Invalid Whisper config: decoder_attention_heads={decoderAttentionHeads.val} must divide d_model={dModel.val}"
  let maxTargetPositions ← fieldD? root "max_target_positions" defaults.maxTargetPositions
  let vocabSize ← fieldD? root "vocab_size" defaults.vocabSize
  let layerNormEps ← fieldD? root "layer_norm_eps" defaults.layerNormEps
  let ⟨hEps⟩ ← if h : 0 < layerNormEps then pure (PLift.up h) else
    throw s!"Invalid Whisper config: layer_norm_eps={layerNormEps} must be positive"
  let eosTokenId ← tokenIdFieldD? root "eos_token_id" defaults.eosTokenId
  let ⟨hEos⟩ ← if h : eosTokenId.toNat < vocabSize.val then pure (PLift.up h) else
    throw s!"Invalid Whisper config: eos_token_id={eosTokenId} must be below vocab_size={vocabSize.val}"
  let decoderStartTokenId ← tokenIdFieldD? root "decoder_start_token_id" defaults.decoderStartTokenId
  let ⟨hStart⟩ ← if h : decoderStartTokenId.toNat < vocabSize.val then pure (PLift.up h) else
    throw s!"Invalid Whisper config: decoder_start_token_id={decoderStartTokenId} must be below vocab_size={vocabSize.val}"
  let suppressTokens ← tokenIdArrayFieldD? root "suppress_tokens" defaults.suppressTokens
  let ⟨hSuppress⟩ ← if h : ∀ t ∈ suppressTokens, t.toNat < vocabSize.val then pure (PLift.up h) else
    throw s!"Invalid Whisper config: suppress_tokens must be below vocab_size={vocabSize.val}"
  let beginSuppressTokens ← tokenIdArrayFieldD? root "begin_suppress_tokens" defaults.beginSuppressTokens
  let ⟨hBegin⟩ ← if h : ∀ t ∈ beginSuppressTokens, t.toNat < vocabSize.val then pure (PLift.up h) else
    throw s!"Invalid Whisper config: begin_suppress_tokens must be below vocab_size={vocabSize.val}"
  let activationFunction ← fieldD? root "activation_function" defaults.activationFunction
  let ⟨hActivation⟩ ← if h : activationFunction = "gelu" ∨ activationFunction = "relu" then pure (PLift.up h) else
    throw s!"Invalid Whisper config: unsupported activation_function=\"{activationFunction}\"; this model implements gelu and relu"
  pure {
    numMelBins
    vocabSize
    dModel
    encoderLayers := ← fieldD? root "encoder_layers" defaults.encoderLayers
    encoderAttentionHeads
    encoderFfnDim := ← fieldD? root "encoder_ffn_dim" defaults.encoderFfnDim
    decoderLayers := ← fieldD? root "decoder_layers" defaults.decoderLayers
    decoderAttentionHeads
    decoderFfnDim := ← fieldD? root "decoder_ffn_dim" defaults.decoderFfnDim
    maxSourcePositions := ← fieldD? root "max_source_positions" defaults.maxSourcePositions
    maxTargetPositions
    activationFunction
    layerNormEps
    eosTokenId
    decoderStartTokenId
    suppressTokens
    beginSuppressTokens
    encoderHeadsDivide := hEnc
    decoderHeadsDivide := hDec
    layerNormEpsPos := hEps
    eosInVocab := hEos
    startInVocab := hStart
    suppressInVocab := hSuppress
    beginSuppressInVocab := hBegin
    activationSupported := hActivation
  }

def loadFromFile (path : System.FilePath) (defaults : WhisperConfig := {}) : IO WhisperConfig := do
  IO.ofExcept (loadFromJson (← parseFile path) defaults)

def loadFromPretrainedDir (modelDir : System.FilePath) (defaults : WhisperConfig := {}) : IO WhisperConfig :=
  loadFromFile (modelDir / "config.json") defaults

end WhisperConfig

end Tyr.Whisper
