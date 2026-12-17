/-
  Tyr/Model/Qwen3TTS/ConfigIO.lean

  JSON config loader for Qwen3-TTS HuggingFace `config.json`.
-/
import Tyr.Model.Qwen3TTS.Config
import Tyr.IO.ConfigJson
import Tyr.Lib.Tokenizer.ConfigJson
open Tyr.Tokenizer

namespace Tyr.Qwen3TTS

open Lean ConfigJson

/-- A `{name: token id}` object at `key`, `default` when absent. -/
private def tokenIdMapD? (j : Json) (key : String) (default : Array (String × UInt32)) :
    Except String (Array (String × UInt32)) := do
  let some obj ← objectField? j key | pure default
  let some (entries : Std.TreeMap.Raw String Json) := (match obj with | .obj kvs => some kvs | _ => none)
    | pure default
  entries.foldlM (init := #[]) fun out name _ => do
    pure (out.push (name, ← tokenIdFieldD? obj name 0))

/-- Behavior both decoders hard-code: SiLU MLP, no attention bias, no sliding window. -/
private def requireQwenLayer (j : Json) : Except String Unit := do
  requireOneOf j "hidden_act" ["silu"]
  requireEq j "attention_bias" false
  requireEq j "use_sliding_window" false

/-- Plain RoPE; `default` scaling with an mrope section equals plain RoPE for the
talker's identical position rows. -/
private def requirePlainRope (j : Json) : Except String Unit := do
  match ← member? j "rope_scaling" with
  | none | some .null => pure ()
  | some scaling =>
    let kind : Option String ← firstFieldD? scaling ["rope_type", "type"] none
    unless kind == some "default" do
      throw s!"unsupported 'rope_scaling' = {scaling.compress}; this model implements plain RoPE"

private def parseCodePredictorConfig (j : Json) (d : TalkerCodePredictorConfig := {}) :
    Except String TalkerCodePredictorConfig := do
  requireQwenLayer j
  requirePlainRope j
  let heads ← fieldD? j "num_attention_heads" d.numAttentionHeads
  let kvHeads ← fieldD? j "num_key_value_heads" d.numKeyValueHeads
  let ⟨hHeads⟩ ← if h : kvHeads.val ∣ heads.val then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS code predictor config: num_key_value_heads={kvHeads.val} must divide num_attention_heads={heads.val}"
  let headDim ← fieldD? j "head_dim" d.headDim
  let ⟨hHeadDim⟩ ← if h : 0 < headDim ∧ 2 ∣ headDim then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS code predictor config: head_dim={headDim} must be positive and even"
  let ropeTheta ← fieldD? j "rope_theta" d.ropeTheta
  let ⟨hTheta⟩ ← if h : 0 < ropeTheta then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS code predictor config: rope_theta={ropeTheta} must be positive"
  let rmsNormEps ← fieldD? j "rms_norm_eps" d.rmsNormEps
  let ⟨hEps⟩ ← if h : 0 < rmsNormEps then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS code predictor config: rms_norm_eps={rmsNormEps} must be positive"
  let vocabSize ← fieldD? j "vocab_size" d.vocabSize
  let ⟨hVocab⟩ ← if h : 0 < vocabSize then pure (PLift.up h) else
    throw "Invalid Qwen3-TTS code predictor config: vocab_size must be positive"
  pure {
    vocabSize
    hiddenSize := ← fieldD? j "hidden_size" d.hiddenSize
    intermediateSize := ← fieldD? j "intermediate_size" d.intermediateSize
    numHiddenLayers := ← fieldD? j "num_hidden_layers" d.numHiddenLayers
    numAttentionHeads := heads
    numKeyValueHeads := kvHeads
    halfHeadDim := ⟨headDim / 2, by omega⟩
    rmsNormEps
    ropeTheta
    kvHeadsDivide := hHeads
    ropeThetaPos := hTheta
    rmsNormEpsPos := hEps
    vocabSizePos := hVocab
  }

private def parseTalkerConfig (j : Json) (d : TalkerConfig := {}) : Except String TalkerConfig := do
  requireQwenLayer j
  requirePlainRope j
  let codePredictorConfig ← match ← objectField? j "code_predictor_config" with
    | some cp => parseCodePredictorConfig cp d.codePredictorConfig
    | none => pure d.codePredictorConfig
  let numCodeGroups ← fieldD? j "num_code_groups" d.numCodeGroups
  let ⟨hGroups⟩ ← if h : 1 < numCodeGroups then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS talker config: num_code_groups={numCodeGroups} must exceed 1"
  let heads ← fieldD? j "num_attention_heads" d.numAttentionHeads
  let kvHeads ← fieldD? j "num_key_value_heads" d.numKeyValueHeads
  let ⟨hHeads⟩ ← if h : kvHeads.val ∣ heads.val then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS talker config: num_key_value_heads={kvHeads.val} must divide num_attention_heads={heads.val}"
  let headDim ← fieldD? j "head_dim" d.headDim
  let ⟨hHeadDim⟩ ← if h : 0 < headDim ∧ 2 ∣ headDim then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS talker config: head_dim={headDim} must be positive and even"
  let ropeTheta ← fieldD? j "rope_theta" d.ropeTheta
  let ⟨hTheta⟩ ← if h : 0 < ropeTheta then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS talker config: rope_theta={ropeTheta} must be positive"
  let rmsNormEps ← fieldD? j "rms_norm_eps" d.rmsNormEps
  let ⟨hEps⟩ ← if h : 0 < rmsNormEps then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS talker config: rms_norm_eps={rmsNormEps} must be positive"
  let vocabSize ← fieldD? j "vocab_size" d.vocabSize
  let codecEosTokenId ← tokenIdFieldD? j "codec_eos_token_id" d.codecEosTokenId
  let codecThinkId ← tokenIdFieldD? j "codec_think_id" d.codecThinkId
  let codecNoThinkId ← tokenIdFieldD? j "codec_nothink_id" d.codecNoThinkId
  let codecThinkBosId ← tokenIdFieldD? j "codec_think_bos_id" d.codecThinkBosId
  let codecThinkEosId ← tokenIdFieldD? j "codec_think_eos_id" d.codecThinkEosId
  let codecPadId ← tokenIdFieldD? j "codec_pad_id" d.codecPadId
  let codecBosId ← tokenIdFieldD? j "codec_bos_id" d.codecBosId
  let ⟨hCodec⟩ ← if h : codecEosTokenId.toNat < vocabSize ∧ codecThinkId.toNat < vocabSize ∧
      codecNoThinkId.toNat < vocabSize ∧ codecThinkBosId.toNat < vocabSize ∧
      codecThinkEosId.toNat < vocabSize ∧ codecPadId.toNat < vocabSize ∧ codecBosId.toNat < vocabSize then
      pure (PLift.up h)
    else
      throw s!"Invalid Qwen3-TTS talker config: codec special ids must be below vocab_size={vocabSize}"
  if let some (.obj speakers) ← objectField? j "spk_id" then
    unless speakers.isEmpty do
      throw "Unsupported Qwen3-TTS talker config: named speakers (spk_id) are not implemented"
  let codecLanguageId ← tokenIdMapD? j "codec_language_id" d.codecLanguageId
  let ⟨hLang⟩ ← if h : ∀ e ∈ codecLanguageId, e.2.toNat < vocabSize then pure (PLift.up h) else
    throw s!"Invalid Qwen3-TTS talker config: codec_language_id values must be below vocab_size={vocabSize}"
  pure {
    codePredictorConfig
    vocabSize
    hiddenSize := ← fieldD? j "hidden_size" d.hiddenSize
    intermediateSize := ← fieldD? j "intermediate_size" d.intermediateSize
    numHiddenLayers := ← fieldD? j "num_hidden_layers" d.numHiddenLayers
    numAttentionHeads := heads
    numKeyValueHeads := kvHeads
    halfHeadDim := ⟨headDim / 2, by omega⟩
    rmsNormEps
    ropeTheta
    numCodeGroups
    textHiddenSize := ← fieldD? j "text_hidden_size" d.textHiddenSize
    textVocabSize := ← fieldD? j "text_vocab_size" d.textVocabSize
    codecEosTokenId, codecThinkId, codecNoThinkId, codecThinkBosId, codecThinkEosId, codecPadId, codecBosId
    codecLanguageId
    residualCodeGroups := hGroups
    kvHeadsDivide := hHeads
    ropeThetaPos := hTheta
    rmsNormEpsPos := hEps
    codecIdsInVocab := hCodec
    languageIdsInVocab := hLang
  }

private def parseSpeakerEncoderConfig (j : Json) (d : SpeakerEncoderConfig := {}) :
    Except String SpeakerEncoderConfig := do
  let channels ← fieldD? j "enc_channels" d.encChannels.toArray
  let kernelSizes ← fieldD? j "enc_kernel_sizes" d.encKernelSizes.toArray
  let dilations ← fieldD? j "enc_dilations" d.encDilations.toArray
  let ⟨hBlocks⟩ ← if h : channels.size = 5 ∧ kernelSizes.size = 5 ∧ dilations.size = 5 then
      pure (PLift.up h)
    else
      throw s!"Invalid speaker encoder config: enc_channels, enc_kernel_sizes and enc_dilations need one entry per TDNN block (5), got {channels}, {kernelSizes} and {dilations}"
  let encChannels : Vector Nat 5 := ⟨channels, hBlocks.1⟩
  let encKernelSizes : Vector Nat 5 := ⟨kernelSizes, hBlocks.2.1⟩
  let encDilations : Vector Nat 5 := ⟨dilations, hBlocks.2.2⟩
  let hPadding ← if h :
      SameConv (encKernelSizes[0]) (encDilations[0]) ∧
      SameConv (encKernelSizes[1]) (encDilations[1]) ∧
      SameConv (encKernelSizes[2]) (encDilations[2]) ∧
      SameConv (encKernelSizes[3]) (encDilations[3]) ∧
      SameConv (encKernelSizes[4]) (encDilations[4]) then pure (PLift.up h) else
    throw s!"Invalid speaker encoder config: every TDNN block needs a positive kernel and dilation with dilation * (kernel - 1) even, got kernels {kernelSizes} and dilations {dilations}"
  let hResidual ← if h :
      encChannels[0] = encChannels[1] ∧
      encChannels[1] = encChannels[2] ∧
      encChannels[2] = encChannels[3] then pure (PLift.up h) else
    throw s!"Invalid speaker encoder config: enc_channels {channels} must be equal across the SE-Res2Net blocks"
  let hMfa ← if h : encChannels[4] =
      encChannels[1] + encChannels[2] + encChannels[3] then pure (PLift.up h) else
    throw s!"Invalid speaker encoder config: enc_channels[4] must equal the sum of enc_channels[1..3], got {channels}"
  let encRes2NetScale ← fieldD? j "enc_res2net_scale" d.encRes2NetScale
  let hScale ← if h : 2 ≤ encRes2NetScale ∧ encRes2NetScale ∣ encChannels[0] then pure (PLift.up h) else
    throw s!"Invalid speaker encoder config: enc_res2net_scale={encRes2NetScale} must be at least 2 and divide enc_channels[0]"
  let sampleRate ← fieldD? j "sample_rate" d.sampleRate
  let melDim ← fieldD? j "mel_dim" d.melDim
  let encDim ← fieldD? j "enc_dim" d.encDim
  let encAttentionChannels ← fieldD? j "enc_attention_channels" d.encAttentionChannels
  let encSeChannels ← fieldD? j "enc_se_channels" d.encSeChannels
  let hChannels ← if h : 0 < encChannels[0] ∧ 0 < encChannels[1] then pure (PLift.up h) else
    throw s!"Invalid speaker encoder config: enc_channels={channels} must be positive"
  pure {
    melDim
    encDim
    encChannels
    encKernelSizes
    encDilations
    encAttentionChannels
    encRes2NetScale
    encSeChannels
    sampleRate
    sameConvs := PLift.down hPadding
    residualChannels := PLift.down hResidual
    res2NetScale := PLift.down hScale
    mfaChannels := PLift.down hMfa
    channelsPos := PLift.down hChannels
  }

namespace Qwen3TTSConfig

def loadFromJson (root : Json) (defaults : Qwen3TTSConfig := {}) : Except String Qwen3TTSConfig := do
  let talkerConfig ← match ← objectField? root "talker_config" with
    | some j => parseTalkerConfig j defaults.talkerConfig
    | none => pure defaults.talkerConfig
  let speakerEncoderConfig ← match ← objectField? root "speaker_encoder_config" with
    | some j => parseSpeakerEncoderConfig j defaults.speakerEncoderConfig
    | none => pure defaults.speakerEncoderConfig
  let ttsModelType ← fieldD? root "tts_model_type" defaults.ttsModelType
  let ⟨hSpeaker⟩ ← if h : ttsModelType = "base" → speakerEncoderConfig.encDim = talkerConfig.hiddenSize then
      pure (PLift.up h)
    else
      throw s!"Invalid Qwen3-TTS config: speaker enc_dim={speakerEncoderConfig.encDim} must equal talker hidden_size={talkerConfig.hiddenSize}"
  let imStartTokenId ← tokenIdFieldD? root "im_start_token_id" defaults.imStartTokenId
  let imEndTokenId ← tokenIdFieldD? root "im_end_token_id" defaults.imEndTokenId
  let ttsPadTokenId ← tokenIdFieldD? root "tts_pad_token_id" defaults.ttsPadTokenId
  let ttsBosTokenId ← tokenIdFieldD? root "tts_bos_token_id" defaults.ttsBosTokenId
  let ttsEosTokenId ← tokenIdFieldD? root "tts_eos_token_id" defaults.ttsEosTokenId
  let textVocab := talkerConfig.textVocabSize
  let ⟨hText⟩ ← if h : imStartTokenId.toNat < textVocab ∧ imEndTokenId.toNat < textVocab ∧
      ttsPadTokenId.toNat < textVocab ∧ ttsBosTokenId.toNat < textVocab ∧ ttsEosTokenId.toNat < textVocab then
      pure (PLift.up h)
    else
      throw s!"Invalid Qwen3-TTS config: prompt text ids must be below text_vocab_size={textVocab}"
  pure {
    talkerConfig, speakerEncoderConfig, ttsModelType
    imStartTokenId, imEndTokenId, ttsPadTokenId, ttsBosTokenId, ttsEosTokenId
    textIdsInVocab := hText
    speakerMatchesTalker := hSpeaker
  }

/-- Load Qwen3-TTS config from a HuggingFace `config.json` file. -/
def loadFromFile (path : System.FilePath) (defaults : Qwen3TTSConfig := {}) : IO Qwen3TTSConfig := do
  IO.ofExcept (loadFromJson (← parseFile path) defaults)

/-- Load Qwen3-TTS config from a model directory containing `config.json`. -/
def loadFromPretrainedDir (modelDir : System.FilePath) (defaults : Qwen3TTSConfig := {}) : IO Qwen3TTSConfig :=
  loadFromFile (modelDir / "config.json") defaults

end Qwen3TTSConfig

end Tyr.Qwen3TTS
