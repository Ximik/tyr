/-
  Tyr/Model/Qwen3ASR/Model.lean

  Lean-native Qwen3-ASR thinker + top-level model:
  - audio tower
  - text decoder
  - LM head (ASR / forced-aligner shape aware)
  - rope-delta helpers + greedy generation utilities
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.Core
import Tyr.Core.TensorStruct.Derive
import Tyr.Model.Qwen.Model
import Tyr.Model.Qwen.Layer
import Tyr.Lib.RoPE
import Tyr.Lib.Inference.Generation
import Tyr.Model.Qwen3ASR.Config
import Tyr.Model.Qwen3ASR.AudioEncoder
import Tyr.Model.Qwen3ASR.ForcedAligner
import Tyr.Lib.Module.Init
import Tyr.Core.Typed.Indices

namespace Tyr.Qwen3ASR

variable {device : Device} {dtype featureDType : DType}
variable [DType.RealFloating dtype]
open Tyr.Module

abbrev TextQwenConfig (cfg : ThinkerConfig) : Qwen.QwenConfig :=
  TextConfig.toQwenConfig cfg.textConfig

abbrev ThinkerLmVocabSize (cfg : ThinkerConfig) : Nat :=
  ThinkerConfig.lmHeadOutDim cfg

private def eosVectorOnDevice {batch vocab : Nat}
    (eosTokenIds : Array (Fin vocab))
    (device : Device)
    : Option (Indices #[batch] vocab device) :=
  eosTokenIds[0]?.map (Indices.full #[batch] · device)

/-- Whether the LM head scores text tokens, which greedy text generation feeds back. -/
private def textHead (cfg : ThinkerConfig) : IO (PLift (ThinkerLmVocabSize cfg ≤ cfg.textConfig.vocabSize)) :=
  if h : ThinkerLmVocabSize cfg ≤ cfg.textConfig.vocabSize then pure (PLift.up h) else
    throw <| IO.userError "greedy text generation needs the text LM head, not the forced-aligner classifier"

private def buildLengthMask {batch maxLen : Nat} (lengths : Array Nat) : Tensor { device := device, shape := #[batch, maxLen], dtype := .Int64 } :=
  let vals : Array Int64 := Array.ofFn (n := batch * maxLen) fun k =>
    if k.val % maxLen < lengths.getD (k.val / maxLen) 0 then 1 else 0
  (Tensor.fromInt64ArrayShaped vals #[batch, maxLen] (by simp [vals])).to device

private def maskRowCounts {batch seq : Nat} (attentionMask : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) : IO (Array Nat) := do
  let flat : Tensor { device := device, shape := #[batch * seq], dtype := .Int64 } := Tensor.reshape (Tensor.toInt64 attentionMask) #[batch * seq]
  let vals := Tensor.toUInt64Array flat
  let mut counts : Array Nat := Array.mkEmpty batch
  for b in [:batch] do
    let mut c : Nat := 0
    for t in [:seq] do
      if vals.getD (b * seq + t) 0 != 0 then
        c := c + 1
    counts := counts.push c
  pure counts

/-- Derive per-batch position rows used by reference `get_rope_index`.
    Padded tokens map to position `1`; valid tokens are `0,1,2,...`. -/
private def positionRowsFromMask {batch seq : Nat}
    (attentionMask : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    : IO (Array (Array Nat)) := do
  let flat : Tensor { device := device, shape := #[batch * seq], dtype := .Int64 } := Tensor.reshape (Tensor.toInt64 attentionMask) #[batch * seq]
  let vals := Tensor.toUInt64Array flat
  let mut rows : Array (Array Nat) := Array.mkEmpty batch
  for b in [:batch] do
    let mut row : Array Nat := Array.mkEmpty seq
    let mut running : Nat := 0
    for t in [:seq] do
      let v := vals.getD (b * seq + t) 0
      if v == 0 then
        row := row.push 1
      else
        row := row.push running
        running := running + 1
    rows := rows.push row
  pure rows

/-- Gather `[seq, half]` rotary table rows using explicit per-token positions. -/
private def gatherRowsByPositions {seq half : Nat}
    (table : Tensor { device := device, shape := #[seq, half], dtype := .Float32 })
    (positions : Array Nat)
    : Tensor { device := device, shape := #[seq, half], dtype := .Float32 } :=
  let idx : Indices #[seq] seq device :=
    (Indices.ofFn fun (i : Fin seq) => (⟨min (positions.getD i.val 0) (seq - 1), by have := i.isLt; omega⟩ : Fin seq)).to device
  let idx2d : Indices #[seq, half] seq device := (idx.reshape #[seq, 1]).broadcastTo #[seq, half]
  Tensor.gather table 0 idx2d

/-- Output container mirroring `...CausalLMOutputWithPast` fields that are
    currently represented in the Lean port. -/
structure Qwen3ASRThinkerCausalLMOutput (cfg : ThinkerConfig) (batch seq : Nat) (dtype : DType := .Float32) where
  logits : Tensor { dtype := dtype, device := device, shape := #[batch, seq, ThinkerLmVocabSize cfg] }
  ropeDeltas : Option (Tensor { device := device, shape := #[batch, 1], dtype := .Int64 }) := none

/-- Thinker model: audio encoder + text decoder + LM head. -/
structure Qwen3ASRThinkerForConditionalGeneration (cfg : ThinkerConfig) (dtype : DType := .Float32) where
  audioTower : AudioEncoder (device := device) (dtype := dtype) cfg.audioConfig
  textModel : Qwen.Qwen3Model (device := device) (TextQwenConfig cfg) dtype
  audioProjectionWeight : Tensor { dtype := dtype, device := device, shape := #[cfg.textConfig.hiddenSize, cfg.audioConfig.outputDim] }
  audioProjectionBias : Tensor { dtype := dtype, device := device, shape := #[cfg.textConfig.hiddenSize] }
  lmHead : Tensor { dtype := dtype, device := device, shape := #[ThinkerLmVocabSize cfg, cfg.textConfig.hiddenSize] }
  deriving TensorStruct

namespace Qwen3ASRThinkerForConditionalGeneration

def init (cfg : ThinkerConfig) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg) := do
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let audioTower ← AudioEncoder.init (device := device) (dtype := dtype) cfg.audioConfig
  let textModel ← Qwen.Qwen3Model.init (device := device) (TextQwenConfig cfg) dtype
  let audioProjectionWeight ← do
    have h := cfg.audioMatchesText
    let eye : Tensor { dtype := dtype, device := device, shape := #[cfg.textConfig.hiddenSize, cfg.textConfig.hiddenSize] } ←
      Tensor.parameter ((Tensor.eyeFor (n := cfg.textConfig.hiddenSize) dtype device))
    let eye' : Tensor { dtype := dtype, device := device, shape := #[cfg.textConfig.hiddenSize, cfg.audioConfig.outputDim] } := by
      simpa [h] using eye
    pure eye'
  let audioProjectionBias ← initBias (device := device) #[cfg.textConfig.hiddenSize] dtype
  let lmHead ← initWeight (device := device) #[ThinkerLmVocabSize cfg, cfg.textConfig.hiddenSize] cfg.textConfig.hiddenSize dtype
  pure { audioTower, textModel, audioProjectionWeight, audioProjectionBias, lmHead }

def embedText {batch textSeq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (textIds : Indices #[batch, textSeq] cfg.textConfig.vocabSize device)
    : Tensor { dtype := dtype, device := device, shape := #[batch, textSeq, cfg.textConfig.hiddenSize] } :=
  Tensor.embedding textIds m.textModel.embed_tokens

def projectAudio {batch audioSeq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (audioFeatures : Tensor { dtype := dtype, device := device, shape := #[batch, audioSeq, cfg.audioConfig.outputDim] })
    : Tensor { dtype := dtype, device := device, shape := #[batch, audioSeq, cfg.textConfig.hiddenSize] } :=
  Tensor.affine3d audioFeatures m.audioProjectionWeight m.audioProjectionBias

def buildInputsFromText {batch textSeq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (textIds : Indices #[batch, textSeq] cfg.textConfig.vocabSize device)
    : Tensor { dtype := dtype, device := device, shape := #[batch, textSeq, cfg.textConfig.hiddenSize] } :=
  embedText m textIds

def buildInputsFromAudioAndText {batch audioSeq textSeq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (audioFeatures : Tensor { dtype := dtype, device := device, shape := #[batch, audioSeq, cfg.audioConfig.outputDim] })
    (textIds : Indices #[batch, textSeq] cfg.textConfig.vocabSize device)
    : Tensor { dtype := dtype, device := device, shape := #[batch, audioSeq + textSeq, cfg.textConfig.hiddenSize] } :=
  let audioEmb := projectAudio m audioFeatures
  let textEmb := embedText m textIds
  Tensor.cat audioEmb textEmb 1

def forwardEmbeds {batch seq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.textConfig.hiddenSize] })
    (attnMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, ThinkerLmVocabSize cfg] } :=
  let (cos, sin) :=
    Tensor.rotaryFreqs
      seq
      cfg.textConfig.halfHeadDim
      cfg.textConfig.ropeTheta
      inputsEmbeds.device
  let hidden := match attnMask with
    | some mask =>
      m.textModel.layers.foldl
        (fun h layer => layer.forwardMasked cfg.textConfig.headsValid.2.2 h cos sin mask true)
        inputsEmbeds
    | none =>
      m.textModel.layers.foldl
        (fun h layer => layer.forward cfg.textConfig.headsValid.2.2 h cos sin true)
        inputsEmbeds
  let hidden := m.textModel.norm.forward3d hidden
  Tensor.linear3d hidden m.lmHead

private def forwardEmbedsMaskedWithPositionRows {batch seq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.textConfig.hiddenSize] })
    (attnMask : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, ThinkerLmVocabSize cfg] }) := do
  let half := cfg.textConfig.halfHeadDim
  let (baseCos, baseSin) :=
    Tensor.rotaryFreqs
      seq
      cfg.textConfig.halfHeadDim
      cfg.textConfig.ropeTheta
      inputsEmbeds.device
  let rows ← positionRowsFromMask attnMask

  if hb0 : batch = 0 then
    let support ← dtype.acquireConstantSupport device
    let _ := support.down
    pure (Tensor.zerosFor { shape := #[batch, seq, ThinkerLmVocabSize cfg], dtype, device })
  else
    let perBatchHidden : Vector (Tensor { dtype := dtype, device := device, shape := #[1, seq, cfg.textConfig.hiddenSize] }) batch :=
      Vector.ofFn fun ⟨b, hb⟩ =>
        let row := rows.getD b (Array.replicate seq 0)
        let cosB : Tensor { device := device, shape := #[seq, half], dtype := .Float32 } := gatherRowsByPositions baseCos row
        let sinB : Tensor { device := device, shape := #[seq, half], dtype := .Float32 } := gatherRowsByPositions baseSin row
        let embB : Tensor { dtype := dtype, device := device, shape := #[1, seq, cfg.textConfig.hiddenSize] } := Tensor.slice inputsEmbeds 0 b 1 (_bounds := by simp; omega)
        let maskB : Tensor { device := device, shape := #[1, seq], dtype := .Int64 } := Tensor.slice attnMask 0 b 1 (_bounds := by simp; omega)
        let hiddenB :=
          m.textModel.layers.foldl
            (fun h layer => layer.forwardMasked cfg.textConfig.headsValid.2.2 h cosB sinB maskB true)
            embB
        m.textModel.norm.forward3d hiddenB
    let hidden : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.textConfig.hiddenSize] } :=
      Tensor.reshape (Tensor.catVector perBatchHidden 0 (by simp; omega)) #[batch, seq, cfg.textConfig.hiddenSize] (by simp)
    pure (Tensor.linear3d hidden m.lmHead)

def forwardText {batch textSeq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (textIds : Indices #[batch, textSeq] cfg.textConfig.vocabSize device)
    (attnMask : Option (Tensor { device := device, shape := #[batch, textSeq], dtype := .Int64 }) := none)
    : Tensor { dtype := dtype, device := device, shape := #[batch, textSeq, ThinkerLmVocabSize cfg] } :=
  forwardEmbeds m (buildInputsFromText m textIds) attnMask

def forwardAudioText {batch audioSeq textSeq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (audioFeatures : Tensor { dtype := dtype, device := device, shape := #[batch, audioSeq, cfg.audioConfig.outputDim] })
    (textIds : Indices #[batch, textSeq] cfg.textConfig.vocabSize device)
    (attnMask : Option (Tensor { device := device, shape := #[batch, audioSeq + textSeq], dtype := .Int64 }) := none)
    : Tensor { dtype := dtype, device := device, shape := #[batch, audioSeq + textSeq, ThinkerLmVocabSize cfg] } :=
  forwardEmbeds m (buildInputsFromAudioAndText m audioFeatures textIds) attnMask

def encodeAudio {batch frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] })
    (hf : 0 < frames)
    (attnMask : Option (Tensor { device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames], dtype := .Int64 }) := none)
    : Tensor { dtype := dtype, device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames, cfg.audioConfig.outputDim] } :=
  m.audioTower.forwardInference inputFeatures hf attnMask

def encodeAudioVarLen {batch frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] })
    (featureLens : Array Nat)
    : Tensor { dtype := dtype, device := device, shape := #[batch, AudioEncoderConfig.featExtractOutputLength frames, cfg.audioConfig.outputDim] } :=
  m.audioTower.forwardVarLenInference inputFeatures featureLens

/-- Audio features with explicit training/evaluation attention-dropout effects. -/
def encodeAudioIO {batch frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] })
    (hf : 0 < frames)
    (training : Bool)
    (attnMask : Option (Tensor { device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames], dtype := .Int64 }) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames, cfg.audioConfig.outputDim] }) :=
  m.audioTower.forwardIO inputFeatures hf training attnMask

/-- Chunked audio features with explicit training/evaluation attention dropout. -/
def encodeAudioVarLenIO {batch frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] })
    (featureLens : Array Nat)
    (training : Bool)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, AudioEncoderConfig.featExtractOutputLength frames, cfg.audioConfig.outputDim] }) :=
  m.audioTower.forwardVarLenIO inputFeatures featureLens training

private def featureLengthsFromFeatureMask (cfg : ThinkerConfig) {batch featureSeq : Nat}
    (featureAttentionMask : Tensor { device := device, shape := #[batch, featureSeq], dtype := .Int64 })
    : IO (Array Nat) := do
  let _ := cfg
  let featureLensTensor : Tensor { device := device, shape := #[batch], dtype := .Int64 } := (Tensor.sumDim (Tensor.toInt64 featureAttentionMask) 1 false).reshape #[batch]
  let featureLensRaw := (Tensor.toUInt64Array featureLensTensor).map (·.toNat)
  pure <| featureLensRaw.map (min · featureSeq)

private def getPlaceholderMask2d (cfg : ThinkerConfig) {batch seq : Nat}
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    : Tensor { device := device, shape := #[batch, seq], dtype := .Bool } :=
  inputIds.eq ⟨cfg.audioTokenId.toNat, cfg.audioTokenInVocab⟩

private def getPlaceholderMask (cfg : ThinkerConfig) {batch seq : Nat}
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    : Tensor { device := device, shape := #[batch, seq, cfg.textConfig.hiddenSize], dtype := .Bool } :=
  let mask2d := getPlaceholderMask2d cfg inputIds
  Tensor.broadcastTo (Tensor.reshape mask2d #[batch, seq, 1]) #[batch, seq, cfg.textConfig.hiddenSize]

private def audioValidMaskFromFeatureMask (cfg : ThinkerConfig) {batch featureSeq audioSeq : Nat}
    (featureAttentionMask : Tensor { device := device, shape := #[batch, featureSeq], dtype := .Int64 })
    : IO (Tensor { device := device, shape := #[batch, audioSeq, cfg.textConfig.hiddenSize], dtype := .Bool }) := do
  let featureLens ← featureLengthsFromFeatureMask cfg featureAttentionMask
  let audioLens := AudioEncoderConfig.featExtractOutputLengths featureLens
  let valid2d : Tensor { device := device, shape := #[batch, audioSeq], dtype := .Int64 } := buildLengthMask audioLens
  let valid2dBool : Tensor { device := device, shape := #[batch, audioSeq], dtype := .Bool } := Tensor.eqScalar valid2d 1
  pure <| Tensor.broadcastTo (Tensor.reshape valid2dBool #[batch, audioSeq, 1]) #[batch, audioSeq, cfg.textConfig.hiddenSize]

private def buildInputsEmbeds {batch seq frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (training : Bool := false)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.textConfig.hiddenSize] }) := do
  let inputsEmbeds0 := embedText m inputIds
  match inputFeatures with
  | none => pure inputsEmbeds0
  | some feats =>
    let placeholderMask2d := getPlaceholderMask2d cfg inputIds
    let placeholderLensTensor : Tensor { device := device, shape := #[batch], dtype := .Int64 } := (Tensor.sumDim (Tensor.toInt64 placeholderMask2d) 1 false).reshape #[batch]
    let placeholderLens := (Tensor.toUInt64Array placeholderLensTensor).map (·.toNat)
    let (expectedAudioLens, source) ←
      match featureAttentionMask with
      | some fm =>
        let featureLens ← featureLengthsFromFeatureMask cfg fm
        let audioFeatures := projectAudio m (← encodeAudioVarLenIO m feats featureLens training)
        let validMask ← audioValidMaskFromFeatureMask cfg (audioSeq := AudioEncoderConfig.featExtractOutputLength frames) fm
        pure (AudioEncoderConfig.featExtractOutputLengths featureLens,
          Tensor.maskedSelect audioFeatures (validMask.to audioFeatures.device))
      | none =>
        let audioSeq := AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames
        let ⟨hf⟩ ← if h : 0 < frames then pure (PLift.up h) else
          throw (IO.userError "Qwen3-ASR audio encoding needs at least one feature frame")
        let audioFeatures := projectAudio m (← encodeAudioIO m feats hf training none)
        pure (Array.replicate batch audioSeq,
          ⟨batch * audioSeq * cfg.textConfig.hiddenSize, Tensor.reshape audioFeatures #[batch * audioSeq * cfg.textConfig.hiddenSize]⟩)

    let expectedRows := batch
    if hExpected : expectedAudioLens.size ≠ expectedRows then
      throw <| IO.userError
        s!"audio expected-length row mismatch: expected {expectedRows}, got {expectedAudioLens.size}"
    else if hPlaceholder : placeholderLens.size ≠ expectedRows then
      throw <| IO.userError
        s!"audio placeholder row mismatch: expected {expectedRows}, got {placeholderLens.size}"
    else
      for h : i in [:expectedRows] do
        have : i < expectedRows := h.upper
        let got := placeholderLens[i]'(by omega)
        let expected := expectedAudioLens[i]'(by omega)
        if got = expected then
          pure ()
        else if got = 0 && expected > 0 then
          throw <| IO.userError
            s!"audio placeholder mismatch at batch {i}: expected {expected}, got 0 (silent audio-drop)"
        else if got < expected then
          throw <| IO.userError
            s!"audio placeholder mismatch at batch {i}: expected {expected}, got {got} (too few placeholders)"
        else
          throw <| IO.userError
            s!"audio placeholder mismatch at batch {i}: expected {expected}, got {got} (too many placeholders)"

      let placeholderMask := getPlaceholderMask cfg inputIds
      IO.ofExcept (Tensor.maskedScatter? inputsEmbeds0 placeholderMask source.2)

/-- The per-row RoPE deltas of the reference `get_rope_index`, from attention masks. -/
def ropeDeltas {batch seq : Nat}
    (_m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (attentionMask : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    : IO (Tensor { device := device, shape := #[batch, 1], dtype := .Int64 }) := do
  let flat : Tensor { device := device, shape := #[batch * seq], dtype := .Int64 } := Tensor.reshape (Tensor.toInt64 attentionMask) #[batch * seq]
  let vals := Tensor.toUInt64Array flat

  let mut deltaVals : Array Int64 := Array.mkEmpty batch

  for b in [:batch] do
    let mut running : Nat := 0
    let mut maxPos : Nat := 1
    let mut validCount : Nat := 0

    for t in [:seq] do
      let v := vals.getD (b * seq + t) 0
      if v != 0 then
        let p := running
        running := running + 1
        validCount := validCount + 1
        if p > maxPos then
          maxPos := p

    let delta := (maxPos + 1) - validCount
    deltaVals := deltaVals.push (Int64.ofNat delta)

  pure ((← IO.ofExcept (Tensor.fromInt64ArrayAs? deltaVals #[batch, 1])).to device)

/-- The text model's key/value caches, one per layer. -/
abbrev LayerKVCaches (cfg : ThinkerConfig) (dtype : DType) (batch cap len : Nat) :=
  Qwen.LayerKVCaches (device := device) (TextQwenConfig cfg) dtype batch cap len

/-- The logits at position `pos` of a block's final hidden states. -/
private def logitsAt {batch n : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (hidden : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.textConfig.hiddenSize] })
    (pos : Nat) (h : pos < n)
    : Tensor { dtype := dtype, device := device, shape := #[batch, ThinkerLmVocabSize cfg] } :=
  let last : Tensor { dtype := dtype, device := device, shape := #[batch, 1, cfg.textConfig.hiddenSize] } :=
    Tensor.slice hidden 1 pos 1
  (Tensor.linear3d last m.lmHead).reshape #[batch, ThinkerLmVocabSize cfg]

/-- The logits after one more token, whose keys and values extend `caches`. -/
private def decodeStep {batch maxLen len : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (cosAll : Tensor { device := device, shape := #[maxLen, cfg.textConfig.halfHeadDim], dtype := .Float32 })
    (sinAll : Tensor { device := device, shape := #[maxLen, cfg.textConfig.halfHeadDim], dtype := .Float32 })
    (tokenEmbed : Tensor { dtype := dtype, device := device, shape := #[batch, 1, cfg.textConfig.hiddenSize] })
    (caches : LayerKVCaches (device := device) cfg dtype batch maxLen len) (hlen : len < maxLen)
    : Tensor { dtype := dtype, device := device, shape := #[batch, ThinkerLmVocabSize cfg] } ×
      LayerKVCaches (device := device) cfg dtype batch maxLen (len + 1) :=
  let (hidden, caches) := m.textModel.forwardCached cosAll sinAll tokenEmbed caches hlen
  (logitsAt m hidden 0 (by omega), caches)

private def greedyLoopCached {batch maxLen : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (hHead : ThinkerLmVocabSize cfg ≤ cfg.textConfig.vocabSize)
    (cosAll : Tensor { device := device, shape := #[maxLen, cfg.textConfig.halfHeadDim], dtype := .Float32 })
    (sinAll : Tensor { device := device, shape := #[maxLen, cfg.textConfig.halfHeadDim], dtype := .Float32 })
    (eosTokenIds : Array (Fin cfg.textConfig.vocabSize))
    (eosVector : Option (Indices #[batch] cfg.textConfig.vocabSize device))
    (remaining : Nat)
    {curSeq : Nat}
    (caches : LayerKVCaches (device := device) cfg dtype batch maxLen curSeq)
    (lastLogits : Tensor { dtype := dtype, device := device, shape := #[batch, ThinkerLmVocabSize cfg] })
    (finished : Option (Tensor { device := device, shape := #[batch], dtype := .Bool }))
    (curIds : Indices #[batch, curSeq] cfg.textConfig.vocabSize device)
    (hfit : curSeq + remaining ≤ maxLen)
    : Sigma (fun outSeq => Indices #[batch, outSeq] cfg.textConfig.vocabSize device) :=
  if hr : remaining = 0 then ⟨curSeq, curIds⟩ else

  let indices := Tensor.argmax lastLogits 1 (_nonempty := by simpa using ThinkerConfig.lmHeadOutDim_pos cfg)
  let nextTokRaw : Indices #[batch] cfg.textConfig.vocabSize device := (indices.reshape #[batch]).widen hHead
  let nextTok : Indices #[batch] cfg.textConfig.vocabSize device :=
    match eosVector, finished with
    | some eosTok, some doneMask =>
      let activeMask : Tensor { device := device, shape := #[batch], dtype := .Bool } := Tensor.logicalNot doneMask
      Indices.whereSelect activeMask nextTokRaw eosTok
    | _, _ => nextTokRaw
  let nextCol : Indices #[batch, 1] cfg.textConfig.vocabSize device := nextTok.reshape #[batch, 1]
  let appended : Indices #[batch, curSeq + 1] cfg.textConfig.vocabSize device := Indices.cat curIds nextCol 1

  match eosVector with
  | none =>
    let nextEmb : Tensor { dtype := dtype, device := device, shape := #[batch, 1, cfg.textConfig.hiddenSize] } := m.embedText nextCol
    let (nextLogits, caches') := decodeStep m cosAll sinAll nextEmb caches (by omega)
    greedyLoopCached m hHead cosAll sinAll eosTokenIds none (remaining - 1) caches' nextLogits none appended (by omega)
  | some _ =>
    let reachedEos : Tensor { device := device, shape := #[batch], dtype := .Bool } := Inference.tokenInSet nextTok eosTokenIds
    let finished' : Tensor { device := device, shape := #[batch], dtype := .Bool } :=
      match finished with
      | some doneMask => Tensor.logicalOr doneMask reachedEos
      | none => reachedEos
    let hasActiveRows : Bool := Tensor.any (Tensor.logicalNot finished')
    if !hasActiveRows then
      ⟨curSeq + 1, appended⟩
    else
      let nextEmb : Tensor { dtype := dtype, device := device, shape := #[batch, 1, cfg.textConfig.hiddenSize] } := m.embedText nextCol
      let (nextLogits, caches') := decodeStep m cosAll sinAll nextEmb caches (by omega)
      greedyLoopCached m hHead cosAll sinAll eosTokenIds eosVector (remaining - 1) caches' nextLogits (some finished') appended (by omega)
termination_by remaining

/-- Reusable streaming prompt prefill state for batch=1 greedy decode.
    Carries text-model KV/cos/sin state for the current prompt prefix. -/
structure StreamingPromptCache (cfg : ThinkerConfig) (dtype : DType := .Float32) where
  seq : Nat
  maxLen : Nat
  promptTokenIds : Array UInt32 := #[]
  promptEmbeds : Tensor { dtype := dtype, device := device, shape := #[1, seq, cfg.textConfig.hiddenSize] }
  cosAll : Tensor { device := device, shape := #[maxLen, cfg.textConfig.halfHeadDim], dtype := .Float32 }
  sinAll : Tensor { device := device, shape := #[maxLen, cfg.textConfig.halfHeadDim], dtype := .Float32 }
  kvCaches : LayerKVCaches (device := device) cfg dtype 1 maxLen seq
  lastLogits : Tensor { dtype := dtype, device := device, shape := #[1, ThinkerLmVocabSize cfg] }

/-- Cache slots kept free for generation after a prompt; at least one. -/
private def promptCacheReserve (maxNewTokens : Nat) : Nat := max maxNewTokens 1

/-- A prompt cache holding exactly the `seq` prompt tokens, with room for the reserve. -/
private abbrev PromptCacheFor (cfg : ThinkerConfig) (dtype : DType) (seq maxNewTokens : Nat) :=
  { c : StreamingPromptCache (device := device) (dtype := dtype) cfg //
    c.seq = seq ∧ seq + promptCacheReserve maxNewTokens ≤ c.maxLen }

private def buildStreamingPromptCacheFromEmbeds {seq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[1, seq, cfg.textConfig.hiddenSize] })
    (promptTokenIds : Array UInt32)
    (maxNewTokens : Nat) (hSeq : 0 < seq)
    : IO (PromptCacheFor (device := device) cfg dtype seq maxNewTokens) := do
  let maxLen : Nat := seq + promptCacheReserve maxNewTokens
  let cacheDevice := inputsEmbeds.device
  let (cosAll, sinAll) := Tensor.rotaryFreqs maxLen cfg.textConfig.halfHeadDim cfg.textConfig.ropeTheta cacheDevice
  let support ← dtype.acquireConstantSupport cacheDevice
  let _ := support.down
  let caches0 ← Qwen.allocKVCachesIO (TextQwenConfig cfg) dtype 1 maxLen device (by omega)
  let (hidden, caches) := m.textModel.forwardCached cosAll sinAll inputsEmbeds caches0 (by omega)
  let cachesPrefill : LayerKVCaches (device := device) cfg dtype 1 maxLen seq := Nat.zero_add seq ▸ caches
  let lastLogits := logitsAt m hidden (seq - 1) (by omega)
  pure ⟨{
    seq := seq
    maxLen := maxLen
    promptTokenIds := promptTokenIds
    promptEmbeds := inputsEmbeds
    cosAll := cosAll
    sinAll := sinAll
    kvCaches := cachesPrefill
    lastLogits := lastLogits
  }, rfl, Nat.le_refl _⟩

private def extendStreamingPromptCacheFromEmbeds {seq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (cache : StreamingPromptCache (device := device) (dtype := dtype) cfg)
    (inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[1, seq, cfg.textConfig.hiddenSize] })
    (promptTokenIds : Array UInt32)
    (hlen : cache.seq ≤ seq) (hfit : seq ≤ cache.maxLen)
    : IO { c : StreamingPromptCache (device := device) (dtype := dtype) cfg // c.seq = seq ∧ c.maxLen = cache.maxLen } := do
  if h : cache.seq = seq then
    pure ⟨{
      cache with
      promptTokenIds := promptTokenIds
      promptEmbeds := by simpa [h] using inputsEmbeds
    }, h, rfl⟩
  else
    let added : Tensor { dtype := dtype, device := device, shape := #[1, seq - cache.seq, cfg.textConfig.hiddenSize] } :=
      Tensor.slice inputsEmbeds 1 cache.seq (seq - cache.seq)
    let (hidden, kvCaches) := m.textModel.forwardCached cache.cosAll cache.sinAll added cache.kvCaches (by omega)
    let kvCaches : LayerKVCaches (device := device) cfg dtype 1 cache.maxLen seq :=
      (by omega : cache.seq + (seq - cache.seq) = seq) ▸ kvCaches
    let lastLogits := logitsAt m hidden (seq - cache.seq - 1) (by omega)
    pure ⟨{
      cache with
      seq := seq
      promptTokenIds := promptTokenIds
      promptEmbeds := inputsEmbeds
      kvCaches := kvCaches
      lastLogits := lastLogits
    }, rfl, rfl⟩

/-- The cache for this prompt: `prefixCache` extended when it holds a prefix of the
    prompt and has room for the reserve, otherwise a fresh one. -/
private def streamingPromptCacheFor {seq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[1, seq, cfg.textConfig.hiddenSize] })
    (promptTokenIds : Array UInt32)
    (prefixCache : Option (StreamingPromptCache (device := device) (dtype := dtype) cfg))
    (maxNewTokens : Nat) (hSeq : 0 < seq)
    : IO (PromptCacheFor (device := device) cfg dtype seq maxNewTokens) := do
  match prefixCache with
  | some c =>
    if h : c.seq ≤ seq ∧ seq + promptCacheReserve maxNewTokens ≤ c.maxLen ∧
        c.promptTokenIds.isPrefixOf promptTokenIds = true then
      let ⟨extended, hSeqEq, hMax⟩ ←
        extendStreamingPromptCacheFromEmbeds m c inputsEmbeds promptTokenIds h.1 (by omega)
      pure ⟨extended, hSeqEq, hMax ▸ h.2.1⟩
    else
      buildStreamingPromptCacheFromEmbeds m inputsEmbeds promptTokenIds maxNewTokens hSeq
  | none =>
    buildStreamingPromptCacheFromEmbeds m inputsEmbeds promptTokenIds maxNewTokens hSeq

/-- Text embeddings with audio placeholder replacement. `training` controls audio attention dropout. -/
def forwardWithAux {batch seq frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (attentionMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    (training : Bool := false)
    : IO (Qwen3ASRThinkerCausalLMOutput (device := device) (dtype := dtype) cfg batch seq) := do
  let inputsEmbeds ← buildInputsEmbeds m inputIds inputFeatures featureAttentionMask training
  let logits ←
    match attentionMask with
    | none => pure (forwardEmbeds m inputsEmbeds none)
    | some mask => forwardEmbedsMaskedWithPositionRows m inputsEmbeds mask

  let ropeDeltas ←
    match attentionMask with
    | none => pure none
    | some mask =>
      let ropeRaw ← m.ropeDeltas mask
      let rawVals : Array Nat :=
        (Tensor.toUInt64Array (Tensor.reshape (Tensor.toInt64 ropeRaw) #[batch])).map (·.toNat)
      let validCounts ← maskRowCounts mask
      let mut out : Array Int64 := Array.mkEmpty batch
      for b in [:batch] do
        let raw := rawVals.getD b 0
        let valid := validCounts.getD b 0
        let pad := seq - valid
        let adj := raw - pad
        out := out.push (Int64.ofNat adj)
      let deltas : Tensor { device := device, shape := #[batch, 1], dtype := .Int64 } := (← IO.ofExcept (Tensor.fromInt64ArrayAs? out #[batch, 1])).to device
      pure (some deltas)

  pure { logits, ropeDeltas }

def forward {batch seq frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (attentionMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    (training : Bool := false)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, ThinkerLmVocabSize cfg] }) := do
  return (← m.forwardWithAux inputIds inputFeatures featureAttentionMask attentionMask training).logits

private partial def greedyLoopUncached {batch : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (hHead : ThinkerLmVocabSize cfg ≤ cfg.textConfig.vocabSize)
    {promptSeq : Nat}
    (promptEmbeds : Tensor { dtype := dtype, device := device, shape := #[batch, promptSeq, cfg.textConfig.hiddenSize] })
    (eosTokenIds : Array (Fin cfg.textConfig.vocabSize))
    (eosVector : Option (Indices #[batch] cfg.textConfig.vocabSize device))
    (remaining : Nat)
    (finished : Option (Tensor { device := device, shape := #[batch], dtype := .Bool }))
    {curSeq : Nat}
    (curIds : Indices #[batch, curSeq] cfg.textConfig.vocabSize device)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.textConfig.vocabSize device)) := do
  if remaining == 0 then
    return ⟨curSeq, curIds⟩
  let ⟨hSeq⟩ ← if h : 0 < curSeq then pure (PLift.up h) else
    throw <| IO.userError "generateGreedy requires non-empty prompt sequence"
  let ⟨hPrompt⟩ ← if h : promptSeq ≤ curSeq then pure (PLift.up h) else
    throw <| IO.userError
      s!"generateGreedyUncached prompt boundary mismatch: promptSeq={promptSeq}, curSeq={curSeq}"

  let inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[batch, curSeq, cfg.textConfig.hiddenSize] } :=
    if h : curSeq = promptSeq then
      by simpa [h] using promptEmbeds
    else
      let suffixSeq := curSeq - promptSeq
      let suffixIds : Indices #[batch, suffixSeq] cfg.textConfig.vocabSize device := curIds.slice 1 promptSeq suffixSeq
      let suffixEmbeds : Tensor { dtype := dtype, device := device, shape := #[batch, suffixSeq, cfg.textConfig.hiddenSize] } := m.embedText suffixIds
      (Tensor.cat promptEmbeds suffixEmbeds 1).reshape #[batch, curSeq, cfg.textConfig.hiddenSize]
        (by have : promptSeq + suffixSeq = curSeq := by omega
            simp [this])
  let logits := m.forwardEmbeds inputsEmbeds none
  let lastPos := curSeq - 1
  let last3 : Tensor { dtype := dtype, device := device, shape := #[batch, 1, ThinkerLmVocabSize cfg] } :=
    Tensor.reshape (Tensor.slice logits 1 lastPos 1) #[batch, 1, ThinkerLmVocabSize cfg]
  let last2 : Tensor { dtype := dtype, device := device, shape := #[batch, ThinkerLmVocabSize cfg] } := Tensor.reshape last3 #[batch, ThinkerLmVocabSize cfg]
  let indices := Tensor.argmax last2 1 (_nonempty := by simpa using ThinkerConfig.lmHeadOutDim_pos cfg)
  let nextTokRaw : Indices #[batch] cfg.textConfig.vocabSize device ← pure ((indices.reshape #[batch]).widen hHead)
  let nextTok : Indices #[batch] cfg.textConfig.vocabSize device :=
    match eosVector, finished with
    | some eosTok, some doneMask =>
      let activeMask : Tensor { device := device, shape := #[batch], dtype := .Bool } := Tensor.logicalNot doneMask
      Indices.whereSelect activeMask nextTokRaw eosTok
    | _, _ => nextTokRaw

  let nextCol : Indices #[batch, 1] cfg.textConfig.vocabSize device := nextTok.reshape #[batch, 1]
  let appended : Indices #[batch, curSeq + 1] cfg.textConfig.vocabSize device := Indices.cat curIds nextCol 1

  match eosVector with
  | none =>
    greedyLoopUncached
      m hHead promptEmbeds eosTokenIds none (remaining - 1) none appended
  | some _ =>
    let reachedEos : Tensor { device := device, shape := #[batch], dtype := .Bool } := Inference.tokenInSet nextTok eosTokenIds
    let finished' : Tensor { device := device, shape := #[batch], dtype := .Bool } :=
      match finished with
      | some doneMask => Tensor.logicalOr doneMask reachedEos
      | none => reachedEos
    let hasActiveRows : Bool := Tensor.any (Tensor.logicalNot finished')
    if !hasActiveRows then
      return ⟨curSeq + 1, appended⟩
    else
      greedyLoopUncached
        m hHead
        promptEmbeds
        eosTokenIds
        eosVector
        (remaining - 1)
        (some finished')
        appended

/-- Compatibility path mirroring the previous full re-forward greedy loop.
    Useful for parity checks against the cached generation path. -/
def generateGreedyUncached {batch seq frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.textConfig.vocabSize device)) := do
  let ⟨hHead⟩ ← textHead cfg
  let eosTokenIds ← IO.ofExcept (Inference.eosIndices? eosTokenIds cfg.textConfig.vocabSize)
  if seq == 0 then
    throw <| IO.userError "generateGreedy requires non-empty prompt sequence"
  if maxNewTokens == 0 then
    return ⟨seq, inputIds⟩
  let promptEmbeds ← buildInputsEmbeds m inputIds inputFeatures featureAttentionMask
  let eosVector := eosVectorOnDevice (batch := batch) eosTokenIds device
  greedyLoopUncached
    m hHead
    promptEmbeds
    eosTokenIds
    eosVector
    maxNewTokens
    none
    inputIds

/-- Greedy generation utility (Lean-only, no vLLM dependency).
    Returns generated full sequence `[prompt || new_tokens]` with dynamic output length. -/
def generateGreedy {batch seq frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.textConfig.vocabSize device)) := do
  let ⟨hHead⟩ ← textHead cfg
  let eosTokenIds ← IO.ofExcept (Inference.eosIndices? eosTokenIds cfg.textConfig.vocabSize)
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "generateGreedy requires non-empty prompt sequence"
  if maxNewTokens == 0 then
    return ⟨seq, inputIds⟩

  let inputsEmbeds ← buildInputsEmbeds m inputIds inputFeatures featureAttentionMask
  let cacheDevice := inputsEmbeds.device
  let cacheMaxLen : Nat := seq + maxNewTokens
  let eosVector := eosVectorOnDevice (batch := batch) eosTokenIds cacheDevice
  let (cosAll, sinAll) := Tensor.rotaryFreqs cacheMaxLen cfg.textConfig.halfHeadDim cfg.textConfig.ropeTheta cacheDevice
  let support ← dtype.acquireConstantSupport cacheDevice
  let _ := support.down
  let caches0 ← Qwen.allocKVCachesIO (TextQwenConfig cfg) dtype batch cacheMaxLen device (by omega)
  let (hidden, caches) := m.textModel.forwardCached cosAll sinAll inputsEmbeds caches0 (by omega)
  let caches : LayerKVCaches (device := device) cfg dtype batch cacheMaxLen seq := Nat.zero_add seq ▸ caches
  let lastLogits := logitsAt m hidden (seq - 1) (by omega)
  pure (greedyLoopCached m hHead cosAll sinAll eosTokenIds eosVector maxNewTokens caches lastLogits none inputIds (Nat.le_refl _))

/-- Logits after the prompt (`inputIds` with the audio features in its
placeholders, as in `generateGreedy`) and after each token of `forced` but the
last: the prompt is one block and those tokens another, through the cache.
Position `i` of the result scores the choice of `forced[:, i]`. -/
def forcedLogits {batch seq frames steps : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] }))
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }))
    (forced : Indices #[batch, steps] cfg.textConfig.vocabSize device)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, steps, ThinkerLmVocabSize cfg] }) := do
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "forcedLogits requires non-empty prompt sequence"
  let ⟨hSteps⟩ ← if h : 0 < steps then pure (PLift.up h) else
    throw <| IO.userError "forcedLogits requires at least one forced token"
  let inputsEmbeds ← buildInputsEmbeds m inputIds inputFeatures featureAttentionMask
  let cacheDevice := inputsEmbeds.device
  let cacheMaxLen : Nat := seq + steps
  let (cosAll, sinAll) := Tensor.rotaryFreqs cacheMaxLen cfg.textConfig.halfHeadDim cfg.textConfig.ropeTheta cacheDevice
  let support ← dtype.acquireConstantSupport cacheDevice
  let _ := support.down
  let caches0 ← Qwen.allocKVCachesIO (TextQwenConfig cfg) dtype batch cacheMaxLen device (by omega)
  let (hidden, caches) := m.textModel.forwardCached cosAll sinAll inputsEmbeds caches0 (by omega)
  let first : Tensor { dtype := dtype, device := device, shape := #[batch, 1, ThinkerLmVocabSize cfg] } :=
    (logitsAt m hidden (seq - 1) (by omega)).reshape #[batch, 1, ThinkerLmVocabSize cfg]
  let fed : Indices #[batch, steps - 1] cfg.textConfig.vocabSize device := forced.slice 1 0 (steps - 1)
  let (fedHidden, _) := m.textModel.forwardCached cosAll sinAll (embedText m fed) caches (by omega)
  let rest := Tensor.linear3d fedHidden m.lmHead
  have hcount : 1 + (steps - 1) = steps := by omega
  pure ((Tensor.cat first rest 1).reshape #[batch, steps, ThinkerLmVocabSize cfg] (by simp [hcount]))

/-- `forcedLogits` with the prompt as one block and each forced token a decode
step, the path `generateGreedy` takes. -/
def forcedLogitsByStep {batch seq frames steps : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] }))
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }))
    (forced : Indices #[batch, steps] cfg.textConfig.vocabSize device)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, steps, ThinkerLmVocabSize cfg] }) := do
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "forcedLogitsByStep requires non-empty prompt sequence"
  let ⟨hSteps⟩ ← if h : 0 < steps then pure (PLift.up h) else
    throw <| IO.userError "forcedLogitsByStep requires at least one forced token"
  let inputsEmbeds ← buildInputsEmbeds m inputIds inputFeatures featureAttentionMask
  let cacheDevice := inputsEmbeds.device
  let cacheMaxLen : Nat := seq + steps
  let (cosAll, sinAll) := Tensor.rotaryFreqs cacheMaxLen cfg.textConfig.halfHeadDim cfg.textConfig.ropeTheta cacheDevice
  let support ← dtype.acquireConstantSupport cacheDevice
  let _ := support.down
  let caches0 ← Qwen.allocKVCachesIO (TextQwenConfig cfg) dtype batch cacheMaxLen device (by omega)
  let (hidden, caches) := m.textModel.forwardCached cosAll sinAll inputsEmbeds caches0 (by omega)
  let caches : LayerKVCaches (device := device) cfg dtype batch cacheMaxLen seq := Nat.zero_add seq ▸ caches
  let first := logitsAt m hidden (seq - 1) (by omega)
  let step {len : Nat} (tok : Indices #[batch, 1] cfg.textConfig.vocabSize device)
      (caches : LayerKVCaches (device := device) cfg dtype batch cacheMaxLen len) (h : len < cacheMaxLen) :=
    decodeStep m cosAll sinAll (m.embedText tok) caches h
  pure (Id.run (Inference.forcedByStep step forced hSteps caches first))

/-- Greedy generation with reusable batch=1 prompt-prefix cache.
    Intended for streaming decode where successive prompts typically extend
    previously accepted text prefixes. -/
def generateGreedyFromInputsEmbedsWithPromptCache {seq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[1, seq] cfg.textConfig.vocabSize device)
    (inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[1, seq, cfg.textConfig.hiddenSize] })
    (promptTokenIds : Array UInt32)
    (prefixCache : Option (StreamingPromptCache (device := device) (dtype := dtype) cfg) := none)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ((Sigma (fun outSeq => Indices #[1, outSeq] cfg.textConfig.vocabSize device)) × StreamingPromptCache (device := device) (dtype := dtype) cfg) := do
  let ⟨hHead⟩ ← textHead cfg
  let eosTokenIds ← IO.ofExcept (Inference.eosIndices? eosTokenIds cfg.textConfig.vocabSize)
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "generateGreedyWithPromptCache requires non-empty prompt sequence"
  if promptTokenIds.size != seq then
    throw <| IO.userError
      s!"generateGreedyWithPromptCache prompt-id mismatch: tensor_seq={seq}, prompt_ids={promptTokenIds.size}"
  let ⟨cache, hCacheSeq, hRoom⟩ ←
    streamingPromptCacheFor m inputsEmbeds promptTokenIds prefixCache maxNewTokens hSeq
  if maxNewTokens == 0 then
    pure (⟨seq, inputIds⟩, cache)
  else
    let generated :=
      greedyLoopCached
        m hHead
        cache.cosAll
        cache.sinAll
        eosTokenIds
        (eosVectorOnDevice (batch := 1) eosTokenIds device)
        maxNewTokens
        cache.kvCaches
        cache.lastLogits
        none
        (hCacheSeq ▸ inputIds)
        (by simp only [promptCacheReserve] at hRoom; omega)
    pure (generated, cache)

/-- Greedy generation with reusable batch=1 prompt-prefix cache.
    Intended for streaming decode where successive prompts typically extend
    previously accepted text prefixes. -/
def generateGreedyWithPromptCache {seq frames : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[1, seq] cfg.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[1, cfg.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[1, frames], dtype := .Int64 }) := none)
    (promptTokenIds : Array UInt32)
    (prefixCache : Option (StreamingPromptCache (device := device) (dtype := dtype) cfg) := none)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ((Sigma (fun outSeq => Indices #[1, outSeq] cfg.textConfig.vocabSize device)) × StreamingPromptCache (device := device) (dtype := dtype) cfg) := do
  let inputsEmbeds ← buildInputsEmbeds m inputIds inputFeatures featureAttentionMask
  m.generateGreedyFromInputsEmbedsWithPromptCache
    inputIds
    inputsEmbeds
    promptTokenIds
    prefixCache
    maxNewTokens
    eosTokenIds

/-- Deterministic inference from mel features. -/
def forwardFromMel {batch frames textSeq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] })
    (hf : 0 < frames)
    (textIds : Indices #[batch, textSeq] cfg.textConfig.vocabSize device)
    (attnMask : Option (Tensor { device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames + textSeq], dtype := .Int64 }) := none)
    : Tensor { dtype := dtype, device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames + textSeq, ThinkerLmVocabSize cfg] } :=
  let audio := m.encodeAudio inputFeatures hf
  m.forwardAudioText audio textIds attnMask


/-- Mel-feature forward with explicit audio attention training/evaluation. -/
def forwardFromMelIO {batch frames textSeq : Nat}
    (m : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.audioConfig.numMelBins, frames] })
    (hf : 0 < frames)
    (textIds : Indices #[batch, textSeq] cfg.textConfig.vocabSize device)
    (training : Bool)
    (attnMask : Option (Tensor { device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames + textSeq], dtype := .Int64 }) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.audioConfig frames + textSeq, ThinkerLmVocabSize cfg] }) := do
  let audio ← m.encodeAudioIO inputFeatures hf training
  return m.forwardAudioText audio textIds attnMask

end Qwen3ASRThinkerForConditionalGeneration

/-- Top-level Qwen3-ASR model wrapper with a thinker and audio encoder. -/
structure Qwen3ASRForConditionalGeneration (cfg : Qwen3ASRConfig) (dtype : DType := .Float32) where
  thinker : Qwen3ASRThinkerForConditionalGeneration (device := device) (dtype := dtype) cfg.thinkerConfig
  supportLanguages : Array String := cfg.supportLanguages
  deriving TensorStruct

namespace Qwen3ASRForConditionalGeneration

def init (cfg : Qwen3ASRConfig) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg) := do
  let thinker ← Qwen3ASRThinkerForConditionalGeneration.init (device := device) (dtype := dtype) cfg.thinkerConfig
  pure { thinker, supportLanguages := cfg.supportLanguages }

def getSupportedLanguages (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg) : Array String :=
  m.supportLanguages

def forwardText {batch textSeq : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (textIds : Indices #[batch, textSeq] cfg.thinkerConfig.textConfig.vocabSize device)
    (attnMask : Option (Tensor { device := device, shape := #[batch, textSeq], dtype := .Int64 }) := none)
    : Tensor { dtype := dtype, device := device, shape := #[batch, textSeq, ThinkerLmVocabSize cfg.thinkerConfig] } :=
  m.thinker.forwardText textIds attnMask

/-- Deterministic inference from mel features. -/
def forwardFromMel {batch frames textSeq : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.thinkerConfig.audioConfig.numMelBins, frames] })
    (hf : 0 < frames)
    (textIds : Indices #[batch, textSeq] cfg.thinkerConfig.textConfig.vocabSize device)
    (attnMask : Option (Tensor { device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.thinkerConfig.audioConfig frames + textSeq], dtype := .Int64 }) := none)
    : Tensor { dtype := dtype, device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.thinkerConfig.audioConfig frames + textSeq, ThinkerLmVocabSize cfg.thinkerConfig] } :=
  m.thinker.forwardFromMel inputFeatures hf textIds attnMask


/-- Mel-feature forward with explicit audio attention training/evaluation. -/
def forwardFromMelIO {batch frames textSeq : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.thinkerConfig.audioConfig.numMelBins, frames] })
    (hf : 0 < frames)
    (textIds : Indices #[batch, textSeq] cfg.thinkerConfig.textConfig.vocabSize device)
    (training : Bool)
    (attnMask : Option (Tensor { device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.thinkerConfig.audioConfig frames + textSeq], dtype := .Int64 }) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, AudioEncoderConfig.framesAfterConv3 cfg.thinkerConfig.audioConfig frames + textSeq, ThinkerLmVocabSize cfg.thinkerConfig] }) :=
  m.thinker.forwardFromMelIO inputFeatures hf textIds training attnMask

def forwardWithAux {batch seq frames : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.thinkerConfig.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (attentionMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    (training : Bool := false)
    : IO (Qwen3ASRThinkerCausalLMOutput (device := device) (dtype := dtype) cfg.thinkerConfig batch seq) :=
  m.thinker.forwardWithAux inputIds inputFeatures featureAttentionMask attentionMask training

def forward {batch seq frames : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.thinkerConfig.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (attentionMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    (training : Bool := false)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, ThinkerLmVocabSize cfg.thinkerConfig] }) :=
  m.thinker.forward inputIds inputFeatures featureAttentionMask attentionMask training

def generateGreedy {batch seq frames : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.thinkerConfig.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.thinkerConfig.textConfig.vocabSize device)) :=
  m.thinker.generateGreedy inputIds inputFeatures featureAttentionMask maxNewTokens eosTokenIds

abbrev StreamingPromptCache (cfg : Qwen3ASRConfig) (dtype : DType := .Float32) :=
  Qwen3ASRThinkerForConditionalGeneration.StreamingPromptCache (device := device) (dtype := dtype) cfg.thinkerConfig

/-- Greedy generation with reusable batch=1 streaming prompt cache. -/
def generateGreedyWithPromptCache {seq frames : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[1, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[1, cfg.thinkerConfig.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[1, frames], dtype := .Int64 }) := none)
    (promptTokenIds : Array UInt32)
    (prefixCache : Option (StreamingPromptCache (device := device) (dtype := dtype) cfg) := none)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ((Sigma (fun outSeq => Indices #[1, outSeq] cfg.thinkerConfig.textConfig.vocabSize device)) × StreamingPromptCache (device := device) (dtype := dtype) cfg) :=
  m.thinker.generateGreedyWithPromptCache
    inputIds
    inputFeatures
    featureAttentionMask
    promptTokenIds
    prefixCache
    maxNewTokens
    eosTokenIds

/-- Greedy generation from precomputed input embeddings with reusable
    batch=1 streaming prompt cache. -/
def generateGreedyFromInputsEmbedsWithPromptCache {seq : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[1, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[1, seq, cfg.thinkerConfig.textConfig.hiddenSize] })
    (promptTokenIds : Array UInt32)
    (prefixCache : Option (StreamingPromptCache (device := device) (dtype := dtype) cfg) := none)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ((Sigma (fun outSeq => Indices #[1, outSeq] cfg.thinkerConfig.textConfig.vocabSize device)) × StreamingPromptCache (device := device) (dtype := dtype) cfg) :=
  m.thinker.generateGreedyFromInputsEmbedsWithPromptCache
    inputIds
    inputsEmbeds
    promptTokenIds
    prefixCache
    maxNewTokens
    eosTokenIds

def generateGreedyUncached {batch seq frames : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.thinkerConfig.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.thinkerConfig.textConfig.vocabSize device)) :=
  m.thinker.generateGreedyUncached inputIds inputFeatures featureAttentionMask maxNewTokens eosTokenIds

def alignFromOutputIds {batch seq : Nat}
    (_m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (outputIds : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    (wordLists : Array (Array String))
    (timestampTokenId : UInt32 := cfg.timestampTokenId)
    (timestampSegmentTime : Float := cfg.timestampSegmentTime)
    : IO (Array ForcedAlignResult) :=
  Tyr.Qwen3ASR.alignFromOutputIds inputIds.toTensor outputIds wordLists timestampTokenId timestampSegmentTime

def alignFromLogits {batch seq : Nat}
    (_m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (logits : Tensor { dtype := dtype, device := device, shape := #[batch, seq, ThinkerLmVocabSize cfg.thinkerConfig] })
    (wordLists : Array (Array String))
    (timestampTokenId : UInt32 := cfg.timestampTokenId)
    (timestampSegmentTime : Float := cfg.timestampSegmentTime)
    : IO (Array ForcedAlignResult) :=
  Tyr.Qwen3ASR.alignFromLogits inputIds.toTensor logits (ThinkerConfig.lmHeadOutDim_pos _) wordLists
    timestampTokenId timestampSegmentTime

def alignPrepared {batch seq frames : Nat}
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.thinkerConfig.textConfig.vocabSize device)
    (wordLists : Array (Array String))
    (inputFeatures : Option (Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.thinkerConfig.audioConfig.numMelBins, frames] }) := none)
    (featureAttentionMask : Option (Tensor { device := device, shape := #[batch, frames], dtype := .Int64 }) := none)
    (attentionMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    (timestampTokenId : UInt32 := cfg.timestampTokenId)
    (timestampSegmentTime : Float := cfg.timestampSegmentTime)
    : IO (Array ForcedAlignResult) := do
  let logits ← m.forward inputIds inputFeatures featureAttentionMask attentionMask
  m.alignFromLogits inputIds logits wordLists timestampTokenId timestampSegmentTime

end Qwen3ASRForConditionalGeneration

end Tyr.Qwen3ASR
