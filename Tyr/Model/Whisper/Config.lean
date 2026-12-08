/-
  Tyr/Model/Whisper/Config.lean

  Configuration for Whisper encoder-decoder ASR in Tyr.
-/
import Tyr.Core.FFI.Basic
import Tyr.Lib.Tokenizer.Types

namespace Tyr.Whisper

structure WhisperConfig where
  numMelBins : PosNat := 80
  vocabSize : PosNat := 51865
  dModel : PosNat := 384
  encoderLayers : Nat := 4
  encoderAttentionHeads : PosNat := 6
  encoderFfnDim : Nat := 1536
  decoderLayers : Nat := 4
  decoderAttentionHeads : PosNat := 6
  decoderFfnDim : Nat := 1536
  maxSourcePositions : Nat := 1500
  maxTargetPositions : PosNat := 448
  /-- `"gelu"` or `"relu"`; checked when the config is built. -/
  activationFunction : String := "gelu"
  layerNormEps : Float := 1e-5
  eosTokenId : UInt32 := 50257
  decoderStartTokenId : UInt32 := 50258
  suppressTokens : Array UInt32 := #[]
  beginSuppressTokens : Array UInt32 := #[]
  /-- Attention splits `dModel` into equal heads; checked when the config is built. -/
  encoderHeadsDivide : encoderAttentionHeads.val ∣ dModel.val := by decide
  decoderHeadsDivide : decoderAttentionHeads.val ∣ dModel.val := by decide
  /-- Layer norms divide by `sqrt (var + eps)`; checked when the config is built. -/
  layerNormEpsPos : 0 < layerNormEps := by native_decide
  /-- Special and suppressed tokens index the vocabulary; checked when the config is built. -/
  eosInVocab : eosTokenId.toNat < vocabSize.val := by decide
  startInVocab : decoderStartTokenId.toNat < vocabSize.val := by decide
  suppressInVocab : ∀ t ∈ suppressTokens, t.toNat < vocabSize.val := by decide
  beginSuppressInVocab : ∀ t ∈ beginSuppressTokens, t.toNat < vocabSize.val := by decide
  activationSupported : activationFunction = "gelu" ∨ activationFunction = "relu" := by decide
  deriving Repr


namespace WhisperConfig

def conv2OutputSeq (frames : Nat) : Nat :=
  (frames + 2 - (3 - 1) - 1) / 2 + 1

end WhisperConfig

end Tyr.Whisper
