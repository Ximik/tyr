/-
  Examples/Parity/Qwen3TTSStream.lean

  Parity probe for `tests/suites/parity/tests/qwen3tts_stream.py`. Request:
  `{"dtype", "tensors": <safetensors path>, "max_frames", "repetition_penalty",
  "chunk_frames", "left_context"}`, the file holding the reference's talker
  inputs as for `Examples/Parity/Qwen3TTSTalker.lean`. Streams greedily from
  those inputs through the 12 Hz decoder of the model directory's
  `speech_tokenizer/`; writes the streamed code rows (`codes`,
  `[frames, groups]`) and the audio chunks in order (`wave`, Float32
  `[samples]`).
-/
import Examples.Parity.Common
import Tyr.Model.Qwen3TTS
import Tyr.IO.SafeTensors.Source

namespace Examples.Parity.Qwen3TTSStream

open Lean Tyr Tyr.Qwen3TTS

structure Request where
  dtype : String
  tensors : String
  max_frames : Nat
  repetition_penalty : Float
  chunk_frames : Nat
  left_context : Nat
  deriving FromJson

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : Request ← IO.ofExcept (fromJson? json)
  let some dtype := DType.ofString? request.dtype
    | throw <| IO.userError s!"unknown dtype '{request.dtype}'"
  let dtype ← IO.ofExcept (RealFloatingDType.ofDType? dtype)
  let weights := args.weights.toString
  let cfg ← Qwen3TTSConfig.loadFromPretrainedDir weights
  let ⟨dtypes, model⟩ ← Qwen3TTSForConditionalGeneration.loadSharded weights cfg device {} (some dtype)
  let decoder ← SpeechTokenizer12HzDecoder.loadFromDir s!"{weights}/speech_tokenizer" device
  let hidden := cfg.talkerConfig.hiddenSize
  let src ← SafeTensors.Source.open request.tensors
  let length (name : String) : IO Nat := do
    let some spec := src.spec? name | throw <| IO.userError s!"{request.tensors} has no '{name}'"
    let some n := spec.shape[1]? | throw <| IO.userError s!"'{name}' has shape {spec.shape}"
    pure n
  let seq ← length "inputs_embeds"
  let steps ← length "trailing_text_hidden"
  let ⟨_, inputs⟩ ← src.load "inputs_embeds" #[1, seq, hidden] device
  let ⟨_, trailing⟩ ← src.load "trailing_text_hidden" #[1, steps, hidden] device
  let ⟨_, pad⟩ ← src.load "tts_pad_embed" #[1, 1, hidden] device
  -- Greedy: top-1 sampling at temperature 1 always draws the argmax.
  let top1 : TopK := some ⟨1, by decide⟩
  let opts : Qwen3TTSForConditionalGeneration.StreamingOptions (device := device) cfg dtypes.talker := {
    maxFrames := request.max_frames
    minNewTokens := 2
    temperature := 1.0
    topK := top1
    subtalkerTemperature := 1.0
    subtalkerTopK := top1
    repetitionPenalty := request.repetition_penalty
    suppressTail := 1024
    trailingTextHidden := some ⟨steps, trailing.castDType dtypes.talker.val⟩
    ttsPadEmbed := some (pad.castDType dtypes.talker.val)
    decodeChunkSize := request.chunk_frames
    decodeLeftContext := request.left_context
  }
  let samples ← IO.mkRef (#[] : Array Float)
  let callbacks : Qwen3TTSForConditionalGeneration.StreamingCallbacks (device := device) := {
    onAudioChunk := fun ⟨_, _, chunk⟩ => do
      let values := (chunk.castDType .Float32).toFloatArray
      samples.modify (· ++ values)
  }
  let out ← model.streamFromTalkerInputs (inputs.castDType dtypes.talker.val) opts (some decoder) callbacks
  pure {
    json := Json.mkObj [("codes", toJson (out.codeRows.map (·.map (·.toNat))))]
    tensors := #[("wave", Tensor.toTensor (Tensor.fromFloatArray (← samples.get)))]
  }

end Examples.Parity.Qwen3TTSStream

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.Qwen3TTSStream.probe
