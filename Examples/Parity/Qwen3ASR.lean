/-
  Examples/Parity/Qwen3ASR.lean

  Parity probe for `tests/suites/parity/tests/qwen3asr.py`. `--weights` is the model
  directory with its tokenizer files. Request:
  `{"dtype", "audios": [<16 kHz PCM16 WAV path>], "language", "max_new_tokens", "forced": [[token]]}`.
  Each audio is a row prepared as batched transcription prepares it, forcing
  `language`; the rows are one batch padded as batched transcription pads them.
  Writes the rows' prompts with their audio placeholders one after another
  (`prompt`, `[token]`), each row's greedy tokens after its prompt (`tokens`,
  `[[token]]`) and the Float32 tensors `mel` (each row's valid frames one after
  another, `[1, mels, frames]`), `encoder` (the audio embeddings that fill the
  placeholders, `[audioTokens, hidden]`) and `logits` (`[rows, steps, vocab]`)
  of feeding `forced` after the prompts.
-/
import Examples.Parity.LM
import Tyr.Model.Qwen3ASR
import Tyr.Lib.Tokenizer.ByteLevelBPE

namespace Examples.Parity.Qwen3ASR

open Lean Tyr Tyr.Qwen3ASR

structure Request where
  dtype : String
  audios : Array System.FilePath
  language : String
  max_new_tokens : Nat
  forced : Array (Array Nat)
  deriving FromJson

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : Request ← IO.ofExcept (fromJson? json)
  let some dtype := DType.ofString? request.dtype
    | throw <| IO.userError s!"unknown dtype '{request.dtype}'"
  let dtype ← IO.ofExcept (RealFloatingDType.ofDType? dtype)
  let weights := args.weights.toString
  let cfg ← Qwen3ASRConfig.loadFromPretrainedDir weights
  let language ← IO.ofExcept (normalizeLanguageName request.language)
  IO.ofExcept (validateLanguage cfg.supportLanguages language)
  let tok ← Tyr.Tokenizer.ByteLevelBPETokenizer.load weights
  let pre ← Audio.LogMelConfig.loadFromPretrainedDir weights (requiredSamplingRate := some 16000)
  let ⟨hMel⟩ ← if h : pre.featureSize = cfg.thinkerConfig.audioConfig.numMelBins then pure (PLift.up h) else
    throw <| IO.userError s!"feature_size {pre.featureSize} is not num_mel_bins {cfg.thinkerConfig.audioConfig.numMelBins}"
  let ⟨dtype, model⟩ ← part device "load" (Qwen3ASRForConditionalGeneration.loadSharded weights cfg device (some dtype))
  have : DType.RealFloating dtype.val := inferInstance

  let items ← request.audios.mapM fun path => do
    pure ({ audio := ← Audio.normalizeAudioTo16kFromWav path, context := "", language := some language } : BatchItem)
  let some rows := (← items.mapM (prepareBatchRow model tok pre)).mapM id
    | throw <| IO.userError "an audio is longer than one chunk"
  let ⟨hk⟩ ← if h : 0 < rows.size then pure (PLift.up h) else
    throw <| IO.userError "request has no audio"
  let k := rows.size
  let inputs := BatchInputs.ofRows rows.toVector hk

  let mut mels : Array RawTensor := #[]
  let mut encoders : Array RawTensor := #[]
  for row in rows do
    let valid := (Tensor.sumAll row.featureMask).itemInt.toInt.toNat
    mels := mels.push (RawTensor.slice! (Tensor.toTensor row.features) 2 0 valid)
    let features := Tensor.reshape row.features #[1, cfg.thinkerConfig.audioConfig.numMelBins, row.frames] (by simp [hMel])
    let encoded ← part device "encoder" (model.thinker.encodeAudioVarLenIO features #v[valid] false)
    let audioTokens := AudioEncoderConfig.featExtractOutputLength valid
    encoders := encoders.push <| RawTensor.reshape!
      (RawTensor.slice! (Tensor.toTensor (Tensor.castDType encoded .Float32)) 1 0 audioTokens)
      #[audioTokens, cfg.thinkerConfig.audioConfig.outputDim]

  let features := some (Tensor.reshape inputs.features #[k, cfg.thinkerConfig.audioConfig.numMelBins, inputs.frames] (by simp [hMel, k]))
  let forced ← LM.tokenMatrix request.forced k (request.forced[0]?.map (·.size) |>.getD 0)
    cfg.thinkerConfig.textConfig.vocabSize device
  let ⟨outSeq, generated⟩ ← part device "generate"
    (model.generateGreedy inputs.inputIds features (some inputs.featureMask) request.max_new_tokens #[] (pad := inputs.pad))
  let flat := (generated.toFinArray).map (·.val)
  let tokens := (Array.range k).map fun b => flat.extract (b * outSeq + inputs.seq) ((b + 1) * outSeq)
  let logits ← part device "forced"
    (model.thinker.forcedLogitsByStep inputs.inputIds features (some inputs.featureMask) forced (pad := inputs.pad))
  speedPart args device
    (model.generateGreedy inputs.inputIds features (some inputs.featureMask) request.max_new_tokens #[] (pad := inputs.pad))
  pure {
    json := Json.mkObj [("prompt", toJson (rows.flatMap (·.ids.map (·.val)))), ("tokens", toJson tokens)]
    tensors := #[
      ("mel", RawTensor.catMany! mels 2),
      ("encoder", RawTensor.catMany! encoders 0),
      ("logits", Tensor.toTensor (Tensor.castDType logits .Float32))]
  }

end Examples.Parity.Qwen3ASR

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.Qwen3ASR.probe
