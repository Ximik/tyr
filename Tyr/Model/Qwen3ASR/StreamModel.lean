import Tyr.Model.Qwen3ASR.ConfigIO
import Tyr.Model.Qwen3ASR.Pretrained
import Tyr.Model.Qwen3ASR.Weights
import Tyr.Model.Qwen3ASR.Streaming
import Tyr.Lib.Inference.StreamingConsensus
import Tyr.Model.SileroVAD.VADProvider
import Tyr.Lib.Tokenizer.ByteLevelBPE

namespace Tyr.Qwen3ASR

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]
/-- Separate streaming-native model wrapper.
    This is intentionally parallel to the existing model API so baseline paths
    keep zero additional runtime overhead. -/
structure StreamModel where
  cfg : Qwen3ASRConfig
  device : Device
  dtype : RealFloatingDType
  model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype.val) cfg
  tok : Tyr.Tokenizer.ByteLevelBPETokenizer
  preprocessor : Audio.LogMelConfig
  /-- The preprocessor produces as many mel bins as the audio encoder consumes; checked on load. -/
  melBinsMatch : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins
  modelDir : String

/-- Streaming session mutable state.
    Carries rolling ASR state plus reusable decode prompt cache. -/
structure StreamSession (cfg : Qwen3ASRConfig) (dtype : DType := .Float32) where
  chunkSec : Float := 2.0
  hopSec : Float := 0.5
  chunkSamples : Nat := 32000
  hopSamples : Nat := 8000
  asrState : ASRStreamingState := {}
  context : String := ""
  language : Option String := none
  textConsensus : Tyr.Inference.ConsensusState := {}
  sileroVAD : Option Tyr.SileroVAD.SileroProvider := none
  decodeCache : Option (StreamingDecodeCache (device := device) (dtype := dtype) cfg) := none
  promptCache : Option (StreamingPromptCache (device := device) (dtype := dtype) cfg) := none
  encoderCachedFrames : Nat := 0
  decoderCachedTokens : Nat := 0

structure StreamStepOutput where
  didDecode : Bool := false
  stableAppend : String := ""
  unstableText : String := ""
  fullText : String := ""
  mode : String := "streaming_step"

private def toSamples (sec : Float) : Nat :=
  let n := (sec * 16000.0).round.toUInt64.toNat
  if n == 0 then 1 else n

def loadFromPretrained
    (source : String)
    (device : Device)
    (revision : String := "main")
    (cacheDir : String := Hub.defaultCacheDir) : IO StreamModel := do
  let modelDir ← Pretrained.resolvePretrainedDir source {
    revision := revision
    cacheDir := cacheDir
    includeTokenizer := true
    includePreprocessor := true
  }
  let cfg ← Qwen3ASRConfig.loadFromPretrainedDir modelDir
  let tok ← Tyr.Tokenizer.ByteLevelBPETokenizer.load modelDir
  let preprocessor ← Audio.LogMelConfig.loadFromPretrainedDir modelDir (requiredSamplingRate := some 16000)
  let ⟨melBinsMatch⟩ ← if h : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins then
      pure (PLift.up h)
    else throw (IO.userError s!"Qwen3-ASR preprocessor feature_size {preprocessor.featureSize} does not match num_mel_bins {cfg.thinkerConfig.audioConfig.numMelBins}")
  let ⟨dtype, model⟩ ← Qwen3ASRForConditionalGeneration.loadSharded modelDir cfg device
  pure { cfg, device, dtype, model, tok, preprocessor, melBinsMatch, modelDir }

def newSession
    (m : StreamModel)
    (chunkSec : Float := 2.0)
    (hopSec : Float := 0.5)
    (decodeMode : StreamingDecodeMode := .rollingWindow)
    (context : String := "")
    (language : Option String := none)
    (historyWindows : Nat := 6)
    (confirmWindows : Nat := 3)
    (rollbackTokens : Nat := 2)
    (freezeAfterSteps : Nat := 4)
    (mutableTailTokensWhileSpeech : Nat := 6)
    (sileroVADPath : Option String := none)
    : IO (StreamSession (device := m.device) (dtype := m.dtype.val) m.cfg) := do
  if chunkSec <= 0.0 || hopSec <= 0.0 then
    throw <| IO.userError "chunkSec and hopSec must be > 0"
  let cCfg : Tyr.Inference.ConsensusConfig := {
    historyWindows := historyWindows
    confirmWindows := confirmWindows
    rollbackTokens := rollbackTokens
    freezeAfterSteps := freezeAfterSteps
    mutableTailTokensWhileSpeech := mutableTailTokensWhileSpeech
  }
  let vad ←
    match sileroVADPath with
    | some p =>
      if p.isEmpty then
        pure none
      else
        pure (some (← Tyr.SileroVAD.initSileroProvider p))
    | none => pure none
  let asrState ← initStreamingState
    m.cfg.supportLanguages
    context
    language
    (chunkSizeSec := chunkSec)
    (stepSizeSec := hopSec)
    (decodeMode := decodeMode)
  pure {
    chunkSec := chunkSec
    hopSec := hopSec
    chunkSamples := toSamples chunkSec
    hopSamples := toSamples hopSec
    asrState := asrState
    context := context
    language := language
    textConsensus := { cfg := cCfg }
    sileroVAD := vad
  }

/-- Push PCM16k samples and optionally decode one step.
    Runs streaming decode at hop cadence and updates consensus with VAD
    stabilization signals. -/
def pushAudio
    (m : StreamModel)
    (s : StreamSession (device := m.device) (dtype := m.dtype.val) m.cfg)
    (pcm16k : Array Float)
    (maxNewTokens : Nat := 128)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ((StreamSession (device := m.device) (dtype := m.dtype.val) m.cfg) × StreamStepOutput) := do
  let mut s' := s
  let vadSignal : Tyr.SileroVAD.VADSignal ←
    match s'.sileroVAD with
    | some p =>
      let (p', sig) ← Tyr.SileroVAD.stepSileroProvider p pcm16k
      s' := { s' with sileroVAD := some p' }
      pure sig
    | none =>
      pure { speechActive := true, boundary := false }

  let beforeChunkId := s'.asrState.chunkId
  let (asrNext, decodeCacheNext) ← streamingTranscribeWithModelStateCached
    m.model
    m.tok
    m.preprocessor m.melBinsMatch
    pcm16k
    s'.asrState
    (cache := s'.decodeCache)
    (maxNewTokens := maxNewTokens)
    (eosTokenIds := eosTokenIds)
  let promptCacheNext := decodeCacheNext.bind (fun c => c.promptCache)
  s' := { s' with asrState := asrNext, decodeCache := decodeCacheNext, promptCache := promptCacheNext }
  let decodedSteps := asrNext.chunkId - beforeChunkId
  if decodedSteps == 0 then
    pure (s', { didDecode := false, stableAppend := "", unstableText := "", fullText := "", mode := "streaming_step" })
  else
    let ids := Tyr.Tokenizer.ByteLevelBPETokenizer.encodeText m.tok asrNext.text
    let (cs', delta) := Tyr.Inference.updateWithSignals
      s'.textConsensus ids vadSignal.speechActive vadSignal.boundary (Tyr.Tokenizer.ByteLevelBPETokenizer.decodeText m.tok)
    let decodedSamples := decodedSteps * asrNext.stepSizeSamples
    let s'' := {
      s' with
      textConsensus := cs'
      encoderCachedFrames := s'.encoderCachedFrames + decodedSamples
      decoderCachedTokens := ids.size
    }
    pure (s'', {
      didDecode := true
      stableAppend := delta.stableAppend
      unstableText := delta.unstableText
      fullText := delta.fullText
      mode := "streaming_step"
    })

def flush
    (m : StreamModel)
    (s : StreamSession (device := m.device) (dtype := m.dtype.val) m.cfg)
    (maxNewTokens : Nat := 128)
    : IO ((StreamSession (device := m.device) (dtype := m.dtype.val) m.cfg) × StreamStepOutput) := do
  let beforeChunkId := s.asrState.chunkId
  let (asrNext, decodeCacheNext) ← finishStreamingTranscribeWithModelStateCached
    m.model
    m.tok
    m.preprocessor m.melBinsMatch
    s.asrState
    (cache := s.decodeCache)
    (maxNewTokens := maxNewTokens)
  let promptCacheNext := decodeCacheNext.bind (fun c => c.promptCache)
  let s1 := { s with asrState := asrNext, decodeCache := decodeCacheNext, promptCache := promptCacheNext }
  if asrNext.chunkId == beforeChunkId then
    pure (s1, { didDecode := false, stableAppend := "", unstableText := "", fullText := "", mode := "streaming_step" })
  else
    let ids := Tyr.Tokenizer.ByteLevelBPETokenizer.encodeText m.tok asrNext.text
    let (cs', delta) := Tyr.Inference.updateWithSignals
      s1.textConsensus ids false true (Tyr.Tokenizer.ByteLevelBPETokenizer.decodeText m.tok)
    let s' := {
      s1 with
      textConsensus := cs'
      decoderCachedTokens := ids.size
    }
    pure (s', {
      didDecode := true
      stableAppend := delta.stableAppend
      unstableText := delta.unstableText
      fullText := delta.fullText
      mode := "streaming_step"
    })

end Tyr.Qwen3ASR
