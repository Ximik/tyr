/-  Tyr/Model/Qwen3TTS/Streaming.lean

  Reusable Lean-native Qwen3-TTS streaming interface:
  - stream codec-frame generation from prepared talker inputs
  - optional in-process speech-tokenizer streaming decode
  - callback hooks for per-frame codes and per-chunk audio
-/
import Tyr.Model.Qwen3TTS.Model
import Tyr.Model.Qwen3TTS.SpeechTokenizer

namespace Tyr.Qwen3TTS

variable {device : Device} {dtypes : DTypeLayout}

namespace Qwen3TTSForConditionalGeneration

/-- Runtime options for streaming generation from prepared talker inputs. -/
structure StreamingOptions (cfg : Qwen3TTSConfig) (dtype : RealFloatingDType := float32DType) where
  maxFrames : Nat := 256
  minNewTokens : Nat := 2
  temperature : Float := 0.9
  topK : TopK := none
  topP : Probability := 1
  subtalkerTemperature : Float := 0.9
  subtalkerTopK : TopK := none
  subtalkerTopP : Probability := 1
  repetitionPenalty : Float := 1.05
  suppressTail : Nat := 1024
  trailingTextHidden : Option (Sigma fun trailingSeq => Tensor { shape := #[1, trailingSeq, cfg.talkerConfig.hiddenSize], dtype := dtype.val, device := device }) := none
  ttsPadEmbed : Option (Tensor { shape := #[1, 1, cfg.talkerConfig.hiddenSize], dtype := dtype.val, device := device }) := none
  subtalkerTemperaturesByGroup : Option (Array Float) := none
  subtalkerTopKsByGroup : Option (Array TopK) := none
  subtalkerTopPsByGroup : Option (Array Probability) := none
  decodeChunkSize : Nat := 1
  decodeLeftContext : Nat := 25

/-- Streaming callbacks for generated codec rows and decoded audio chunks. -/
structure StreamingCallbacks where
  onCodeFrame : Nat → Array UInt64 → IO Unit := fun _ _ => pure ()
  onAudioChunk : (Σ samples, Σ dtype : RealFloatingDType, Tensor ⟨#[1, 1, samples], dtype.val, device⟩) → IO Unit :=
    fun _ => pure ()

/-- Final metadata for one streaming run. -/
structure StreamingResult where
  codeRows : Array (Array UInt64)
  lengths : Array Nat
  deriving Repr

/-- Stream from prepared talker inputs (`[1, seq, hidden]`) with optional
    in-process streaming decode.

    When `speechDecoder?` is provided, code rows are decoded incrementally and
    emitted through `callbacks.onAudioChunk` if the talker uses 16 code groups
    (upstream 12Hz tokenizer). -/
def streamFromTalkerInputs {seq : Nat}
    (m : Qwen3TTSForConditionalGeneration (device := device) cfg dtypes)
    (talkerInputs : Tensor { shape := #[1, seq, cfg.talkerConfig.hiddenSize], dtype := dtypes.talker.val, device := device })
    (opts : StreamingOptions (device := device) cfg dtypes.talker := {})
    (speechDecoder? : Option (Σ codecDTypes : SpeechTokenizerDTypes, SpeechTokenizer12HzDecoder (device := device) codecDTypes) := none)
    (callbacks : (StreamingCallbacks (device := device)) := {})
    : IO StreamingResult := do
  let codeRowsRef ← IO.mkRef (#[] : Array (Array UInt64))
  let decodeStateRef? : Option (IO.Ref (SpeechTokenizer12HzDecoder.DecodeStreamState (device := device) 1) ×
      PLift (cfg.talkerConfig.numCodeGroups = 16)) ←
    if h16 : cfg.talkerConfig.numCodeGroups = 16 then
      match speechDecoder? with
      | some ⟨_, dec⟩ =>
        let st : SpeechTokenizer12HzDecoder.DecodeStreamState (device := device) 1 :=
          SpeechTokenizer12HzDecoder.initDecodeStreamState
            opts.decodeChunkSize opts.decodeLeftContext dec.preConvWeight.device
        let stRef ← IO.mkRef st
        pure (some (stRef, ⟨h16⟩))
      | none =>
        pure none
    else
      pure none

  let onFrame : Nat → Indices #[1, cfg.talkerConfig.numCodeGroups] cfg.talkerConfig.codeBound device → IO Unit := fun step frame => do
    let codes : Vector (Fin cfg.talkerConfig.codeBound) cfg.talkerConfig.numCodeGroups :=
      ((frame.reshape #[cfg.talkerConfig.numCodeGroups] (by simp)).toFinVector
        (fun _ => by
          have := cfg.talkerConfig.codecIdsInVocab.1
          simp only [TalkerConfig.codeBound]; omega)).cast (by simp)
    let rowVals := codes.toArray.map (·.val.toUInt64)
    let firstTok := (codes[0]'(by have := cfg.talkerConfig.residualCodeGroups; omega)).val.toUInt64
    if firstTok != cfg.talkerConfig.codecEosTokenId.toUInt64 then
      codeRowsRef.modify (fun rows => rows.push rowVals)
      callbacks.onCodeFrame step rowVals
      match speechDecoder?, decodeStateRef? with
      | some ⟨codecDTypes, dec⟩, some (stRef, PLift.up h16) =>
          let frame16 ← IO.ofExcept (Indices.ofTensor? (frame.reshape #[1, 16, 1] (by simp [h16])).toTensor 2048)
          let st ← stRef.get
          let (st', chunks) := dec.pushDecodeStream st frame16
          stRef.set st'
          for chunk in chunks do
            callbacks.onAudioChunk ⟨chunk.1, ⟨codecDTypes.compute, chunk.2⟩⟩
      | _, _ =>
          pure ()

  let lengths ← TalkerForConditionalGeneration.streamCodes
    cfg.talkerConfig m.talker talkerInputs onFrame
    opts.maxFrames opts.minNewTokens
    opts.temperature opts.topK opts.topP
    opts.subtalkerTemperature opts.subtalkerTopK opts.subtalkerTopP
    opts.repetitionPenalty opts.suppressTail
    opts.trailingTextHidden opts.ttsPadEmbed
    opts.subtalkerTemperaturesByGroup opts.subtalkerTopKsByGroup opts.subtalkerTopPsByGroup

  match speechDecoder?, decodeStateRef? with
  | some ⟨codecDTypes, dec⟩, some (stRef, _) =>
      let st ← stRef.get
      let (_stFinal, chunks) := dec.flushDecodeStream st
      for chunk in chunks do
        callbacks.onAudioChunk ⟨chunk.1, ⟨codecDTypes.compute, chunk.2⟩⟩
  | _, _ =>
      pure ()

  let codeRows ← codeRowsRef.get
  pure { codeRows, lengths }

end Qwen3TTSForConditionalGeneration

end Tyr.Qwen3TTS
