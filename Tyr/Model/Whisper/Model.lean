/-
  Tyr/Model/Whisper/Model.lean

  Native Whisper encoder-decoder model in Tyr.
-/
import Tyr.Model.Whisper.TypedOps
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.LayerNorm
import Tyr.Model.Whisper.Config
import Tyr.Lib.Module.Init
import Tyr.Core.Typed.Indices
import Tyr.Lib.KVCache
import Tyr.Core.TensorStruct.Indexed
open Tyr.Module

namespace Tyr.Whisper

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]
open Tyr.Module

/-- Proves a head split or merge from the `nHeads ∣ dModel` hypothesis in scope. -/
local macro "head_split" : tactic =>
  `(tactic| simp +zetaDelta [Nat.mul_assoc, Nat.mul_div_cancel' ‹_ ∣ _›])

private def activate {s : Shape} (name : String) (x : Tensor { dtype := dtype, device := device, shape := s }) : Tensor { dtype := dtype, device := device, shape := s } :=
  if name == "relu" then
    Tensor.relu x
  else
    Tensor.gelu x

structure WhisperAttention (dModel nHeads : Nat) (dtype : DType := .Float32) where
  qProjWeight : Tensor { dtype := dtype, device := device, shape := #[dModel, dModel] }
  qProjBias : Tensor { dtype := dtype, device := device, shape := #[dModel] }
  kProjWeight : Tensor { dtype := dtype, device := device, shape := #[dModel, dModel] }
  kProjBias : Tensor { dtype := dtype, device := device, shape := #[dModel] }
  vProjWeight : Tensor { dtype := dtype, device := device, shape := #[dModel, dModel] }
  vProjBias : Tensor { dtype := dtype, device := device, shape := #[dModel] }
  outProjWeight : Tensor { dtype := dtype, device := device, shape := #[dModel, dModel] }
  outProjBias : Tensor { dtype := dtype, device := device, shape := #[dModel] }
  deriving TensorStruct

namespace WhisperAttention

def init (dModel nHeads : Nat) (device : Device := .CPU) (dtype : DType := .Float32) : IO (WhisperAttention (device := device) (dtype := dtype) dModel nHeads) := do
  let qProjWeight ← initWeightFor (device := device) (dtype := dtype) #[dModel, dModel] dModel
  let qProjBias ← initBiasFor (device := device) (dtype := dtype) #[dModel]
  let kProjWeight ← initWeightFor (device := device) (dtype := dtype) #[dModel, dModel] dModel
  let kProjBias ← initBiasFor (device := device) (dtype := dtype) #[dModel]
  let vProjWeight ← initWeightFor (device := device) (dtype := dtype) #[dModel, dModel] dModel
  let vProjBias ← initBiasFor (device := device) (dtype := dtype) #[dModel]
  let outProjWeight ← initWeightFor (device := device) (dtype := dtype) #[dModel, dModel] dModel
  let outProjBias ← initBiasFor (device := device) (dtype := dtype) #[dModel]
  pure { qProjWeight, qProjBias, kProjWeight, kProjBias, vProjWeight, vProjBias, outProjWeight, outProjBias }

/-- Project external key/value states once into attention layout.
    Output layout is `[batch, nHeads, kvSeq, headDim]`. -/
def projectKV {batch kvSeq : Nat}
    (m : WhisperAttention (device := device) (dtype := dtype) dModel nHeads) (hdiv : nHeads ∣ dModel)
    (keyValueStates : Tensor { dtype := dtype, device := device, shape := #[batch, kvSeq, dModel] })
    : Tensor { dtype := dtype, device := device, shape := #[batch, nHeads, kvSeq, dModel / nHeads] } × Tensor { dtype := dtype, device := device, shape := #[batch, nHeads, kvSeq, dModel / nHeads] } :=
  let headDim : Nat := dModel / nHeads
  let k : Tensor { dtype := dtype, device := device, shape := #[batch, kvSeq, dModel] } := Tensor.affine3d keyValueStates m.kProjWeight m.kProjBias
  let v : Tensor { dtype := dtype, device := device, shape := #[batch, kvSeq, dModel] } := Tensor.affine3d keyValueStates m.vProjWeight m.vProjBias
  let k : Tensor { dtype := dtype, device := device, shape := #[batch, kvSeq, nHeads, headDim] } := Tensor.reshape k #[batch, kvSeq, nHeads, headDim] (by head_split)
  let v : Tensor { dtype := dtype, device := device, shape := #[batch, kvSeq, nHeads, headDim] } := Tensor.reshape v #[batch, kvSeq, nHeads, headDim] (by head_split)
  (transposeAttention k, transposeAttention v)

/-- Run attention where K/V are already projected and transposed.
    `keyStates` / `valueStates` layout: `[batch, nHeads, kvSeq, headDim]`. -/
def forwardWithProjectedKV {batch qSeq kvSeq : Nat}
    (m : WhisperAttention (device := device) (dtype := dtype) dModel nHeads) (hdiv : nHeads ∣ dModel)
    (queryStates : Tensor { dtype := dtype, device := device, shape := #[batch, qSeq, dModel] })
    (keyStates : Tensor { dtype := dtype, device := device, shape := #[batch, nHeads, kvSeq, dModel / nHeads] })
    (valueStates : Tensor { dtype := dtype, device := device, shape := #[batch, nHeads, kvSeq, dModel / nHeads] })
    (isCausal : Bool := false)
    : Tensor { dtype := dtype, device := device, shape := #[batch, qSeq, dModel] } :=
  let headDim : Nat := dModel / nHeads
  let q : Tensor { dtype := dtype, device := device, shape := #[batch, qSeq, dModel] } := Tensor.affine3d queryStates m.qProjWeight m.qProjBias
  let q : Tensor { dtype := dtype, device := device, shape := #[batch, qSeq, nHeads, headDim] } := Tensor.reshape q #[batch, qSeq, nHeads, headDim] (by head_split)
  let qh : Tensor { dtype := dtype, device := device, shape := #[batch, nHeads, qSeq, headDim] } := transposeAttention q
  let attn : Tensor { dtype := dtype, device := device, shape := #[batch, nHeads, qSeq, headDim] } :=
    Tensor.attentionGQAQKV
      (kvHeads := nHeads)
      qh
      keyStates
      valueStates
      isCausal
      true
  let out : Tensor { dtype := dtype, device := device, shape := #[batch, qSeq, nHeads, headDim] } := fromAttention attn
  let out : Tensor { dtype := dtype, device := device, shape := #[batch, qSeq, dModel] } := Tensor.reshape out #[batch, qSeq, dModel] (by head_split)
  Tensor.affine3d out m.outProjWeight m.outProjBias

def forwardCross {batch qSeq kvSeq : Nat}
    (m : WhisperAttention (device := device) (dtype := dtype) dModel nHeads) (hdiv : nHeads ∣ dModel)
    (queryStates : Tensor { dtype := dtype, device := device, shape := #[batch, qSeq, dModel] })
    (keyValueStates : Tensor { dtype := dtype, device := device, shape := #[batch, kvSeq, dModel] })
    (isCausal : Bool := false)
    : Tensor { dtype := dtype, device := device, shape := #[batch, qSeq, dModel] } :=
  let (kh, vh) := projectKV m hdiv keyValueStates
  forwardWithProjectedKV m hdiv queryStates kh vh isCausal

def forwardSelf {batch seq : Nat}
    (m : WhisperAttention (device := device) (dtype := dtype) dModel nHeads) (hdiv : nHeads ∣ dModel)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, dModel] })
    (isCausal : Bool := false)
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, dModel] } :=
  forwardCross m hdiv x x isCausal

/-- `forwardSelf` with causal attention for a block of `n` positions after the
`len` positions in `cache`, whose keys and values it extends. -/
def forwardSelfCached {batch n cap len : Nat}
    (m : WhisperAttention (device := device) (dtype := dtype) dModel nHeads) (hdiv : nHeads ∣ dModel)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, n, dModel] })
    (cache : KVCache (device := device) batch nHeads (dModel / nHeads) cap len dtype)
    (fits : len + n ≤ cap)
    : Tensor { dtype := dtype, device := device, shape := #[batch, n, dModel] } ×
      KVCache (device := device) batch nHeads (dModel / nHeads) cap (len + n) dtype :=
  let headDim : Nat := dModel / nHeads
  let heads (t : Tensor { dtype := dtype, device := device, shape := #[batch, n, dModel] }) :
      Tensor { dtype := dtype, device := device, shape := #[batch, nHeads, n, headDim] } :=
    transposeAttention (Tensor.reshape t #[batch, n, nHeads, headDim] (by head_split))
  let q := heads (Tensor.affine3d x m.qProjWeight m.qProjBias)
  let k := heads (Tensor.affine3d x m.kProjWeight m.kProjBias)
  let v := heads (Tensor.affine3d x m.vProjWeight m.vProjBias)
  let (attn, cache) := cache.attend (Nat.dvd_refl nHeads) q k v fits
  let out : Tensor { dtype := dtype, device := device, shape := #[batch, n, nHeads, headDim] } := fromAttention attn
  let out : Tensor { dtype := dtype, device := device, shape := #[batch, n, dModel] } := Tensor.reshape out #[batch, n, dModel] (by head_split)
  (Tensor.affine3d out m.outProjWeight m.outProjBias, cache)

end WhisperAttention

structure WhisperEncoderLayer (cfg : WhisperConfig) (dtype : DType := .Float32) where
  selfAttn : WhisperAttention (device := device) (dtype := dtype) cfg.dModel cfg.encoderAttentionHeads
  selfAttnLayerNorm : LayerNorm (device := device) cfg.dModel dtype
  fc1Weight : Tensor { dtype := dtype, device := device, shape := #[cfg.encoderFfnDim, cfg.dModel] }
  fc1Bias : Tensor { dtype := dtype, device := device, shape := #[cfg.encoderFfnDim] }
  fc2Weight : Tensor { dtype := dtype, device := device, shape := #[cfg.dModel, cfg.encoderFfnDim] }
  fc2Bias : Tensor { dtype := dtype, device := device, shape := #[cfg.dModel] }
  finalLayerNorm : LayerNorm (device := device) cfg.dModel dtype
  deriving TensorStruct

namespace WhisperEncoderLayer

def init (cfg : WhisperConfig) (device : Device := .CPU) (dtype : DType := .Float32) : IO (WhisperEncoderLayer (device := device) (dtype := dtype) cfg) := do
  let selfAttn ← WhisperAttention.init (device := device) (dtype := dtype) cfg.dModel cfg.encoderAttentionHeads
  let selfAttnLayerNorm ← initLayerNorm (device := device) (dtype := dtype) cfg.dModel cfg.layerNormEps
  let fc1Weight ← initWeightFor (device := device) (dtype := dtype) #[cfg.encoderFfnDim, cfg.dModel] cfg.dModel
  let fc1Bias ← initBiasFor (device := device) (dtype := dtype) #[cfg.encoderFfnDim]
  let fc2Weight ← initWeightFor (device := device) (dtype := dtype) #[cfg.dModel, cfg.encoderFfnDim] cfg.encoderFfnDim
  let fc2Bias ← initBiasFor (device := device) (dtype := dtype) #[cfg.dModel]
  let finalLayerNorm ← initLayerNorm (device := device) (dtype := dtype) cfg.dModel cfg.layerNormEps
  pure { selfAttn, selfAttnLayerNorm, fc1Weight, fc1Bias, fc2Weight, fc2Bias, finalLayerNorm }

def forward {batch seq : Nat}
    (m : WhisperEncoderLayer (device := device) (dtype := dtype) cfg)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] })
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] } :=
  let h0 := m.selfAttnLayerNorm.forward3d x
  let h1 := m.selfAttn.forwardSelf cfg.encoderHeadsDivide h0 (isCausal := false)
  let x1 := Tensor.add x h1
  let h2 := m.finalLayerNorm.forward3d x1
  let h3 : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.encoderFfnDim] } := Tensor.affine3d h2 m.fc1Weight m.fc1Bias
  let h4 := activate cfg.activationFunction h3
  let h5 : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] } := Tensor.affine3d h4 m.fc2Weight m.fc2Bias
  Tensor.add x1 h5

end WhisperEncoderLayer

structure WhisperDecoderLayer (cfg : WhisperConfig) (dtype : DType := .Float32) where
  selfAttn : WhisperAttention (device := device) (dtype := dtype) cfg.dModel cfg.decoderAttentionHeads
  selfAttnLayerNorm : LayerNorm (device := device) cfg.dModel dtype
  encoderAttn : WhisperAttention (device := device) (dtype := dtype) cfg.dModel cfg.decoderAttentionHeads
  encoderAttnLayerNorm : LayerNorm (device := device) cfg.dModel dtype
  fc1Weight : Tensor { dtype := dtype, device := device, shape := #[cfg.decoderFfnDim, cfg.dModel] }
  fc1Bias : Tensor { dtype := dtype, device := device, shape := #[cfg.decoderFfnDim] }
  fc2Weight : Tensor { dtype := dtype, device := device, shape := #[cfg.dModel, cfg.decoderFfnDim] }
  fc2Bias : Tensor { dtype := dtype, device := device, shape := #[cfg.dModel] }
  finalLayerNorm : LayerNorm (device := device) cfg.dModel dtype
  deriving TensorStruct

namespace WhisperDecoderLayer

def init (cfg : WhisperConfig) (device : Device := .CPU) (dtype : DType := .Float32) : IO (WhisperDecoderLayer (device := device) (dtype := dtype) cfg) := do
  let selfAttn ← WhisperAttention.init (device := device) (dtype := dtype) cfg.dModel cfg.decoderAttentionHeads
  let selfAttnLayerNorm ← initLayerNorm (device := device) (dtype := dtype) cfg.dModel cfg.layerNormEps
  let encoderAttn ← WhisperAttention.init (device := device) (dtype := dtype) cfg.dModel cfg.decoderAttentionHeads
  let encoderAttnLayerNorm ← initLayerNorm (device := device) (dtype := dtype) cfg.dModel cfg.layerNormEps
  let fc1Weight ← initWeightFor (device := device) (dtype := dtype) #[cfg.decoderFfnDim, cfg.dModel] cfg.dModel
  let fc1Bias ← initBiasFor (device := device) (dtype := dtype) #[cfg.decoderFfnDim]
  let fc2Weight ← initWeightFor (device := device) (dtype := dtype) #[cfg.dModel, cfg.decoderFfnDim] cfg.decoderFfnDim
  let fc2Bias ← initBiasFor (device := device) (dtype := dtype) #[cfg.dModel]
  let finalLayerNorm ← initLayerNorm (device := device) (dtype := dtype) cfg.dModel cfg.layerNormEps
  pure {
    selfAttn
    selfAttnLayerNorm
    encoderAttn
    encoderAttnLayerNorm
    fc1Weight
    fc1Bias
    fc2Weight
    fc2Bias
    finalLayerNorm
  }

def forward {batch seq encSeq : Nat}
    (m : WhisperDecoderLayer (device := device) (dtype := dtype) cfg)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] })
    (encoderHidden : Tensor { dtype := dtype, device := device, shape := #[batch, encSeq, cfg.dModel] })
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] } :=
  let h0 := m.selfAttnLayerNorm.forward3d x
  let h1 := m.selfAttn.forwardSelf cfg.decoderHeadsDivide h0 (isCausal := true)
  let x1 := Tensor.add x h1
  let h2 := m.encoderAttnLayerNorm.forward3d x1
  let h3 := m.encoderAttn.forwardCross cfg.decoderHeadsDivide h2 encoderHidden (isCausal := false)
  let x2 := Tensor.add x1 h3
  let h4 := m.finalLayerNorm.forward3d x2
  let h5 : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.decoderFfnDim] } := Tensor.affine3d h4 m.fc1Weight m.fc1Bias
  let h6 := activate cfg.activationFunction h5
  let h7 : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] } := Tensor.affine3d h6 m.fc2Weight m.fc2Bias
  Tensor.add x2 h7

/-- `forward` for a block of `n` positions after the `len` positions in
`selfCache`, whose keys and values it extends, attending the precomputed cross
keys and values. -/
def forwardCached {batch n encSeq cap len : Nat}
    (m : WhisperDecoderLayer (device := device) (dtype := dtype) cfg)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.dModel] })
    (crossK : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.decoderAttentionHeads, encSeq, cfg.dModel / cfg.decoderAttentionHeads] })
    (crossV : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.decoderAttentionHeads, encSeq, cfg.dModel / cfg.decoderAttentionHeads] })
    (selfCache : KVCache (device := device) batch cfg.decoderAttentionHeads (cfg.dModel / cfg.decoderAttentionHeads) cap len dtype)
    (fits : len + n ≤ cap)
    : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.dModel] } ×
      KVCache (device := device) batch cfg.decoderAttentionHeads (cfg.dModel / cfg.decoderAttentionHeads) cap (len + n) dtype :=
  let h0 := m.selfAttnLayerNorm.forward3d x
  let (h1a, selfCache) := m.selfAttn.forwardSelfCached cfg.decoderHeadsDivide h0 selfCache fits
  let x1 := Tensor.add x h1a
  let h2 := m.encoderAttnLayerNorm.forward3d x1
  let h3 := m.encoderAttn.forwardWithProjectedKV cfg.decoderHeadsDivide h2 crossK crossV (isCausal := false)
  let x2 := Tensor.add x1 h3
  let h4 := m.finalLayerNorm.forward3d x2
  let h5 : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.decoderFfnDim] } := Tensor.affine3d h4 m.fc1Weight m.fc1Bias
  let h6 := activate cfg.activationFunction h5
  let h7 : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.dModel] } := Tensor.affine3d h6 m.fc2Weight m.fc2Bias
  (Tensor.add x2 h7, selfCache)

end WhisperDecoderLayer

structure WhisperModel (cfg : WhisperConfig) (dtype : DType := .Float32) where
  encoderConv1Weight : Tensor { dtype := dtype, device := device, shape := #[cfg.dModel, cfg.numMelBins, 3] }
  encoderConv1Bias : Tensor { dtype := dtype, device := device, shape := #[cfg.dModel] }
  encoderConv2Weight : Tensor { dtype := dtype, device := device, shape := #[cfg.dModel, cfg.dModel, 3] }
  encoderConv2Bias : Tensor { dtype := dtype, device := device, shape := #[cfg.dModel] }
  encoderPositionalEmbedding : Tensor { dtype := dtype, device := device, shape := #[cfg.maxSourcePositions, cfg.dModel] }
  encoderLayers : Vector (WhisperEncoderLayer (device := device) (dtype := dtype) cfg) cfg.encoderLayers
  encoderLayerNorm : LayerNorm (device := device) cfg.dModel dtype

  decoderTokenEmbedding : Tensor { dtype := dtype, device := device, shape := #[cfg.vocabSize, cfg.dModel] }
  decoderPositionalEmbedding : Tensor { dtype := dtype, device := device, shape := #[cfg.maxTargetPositions, cfg.dModel] }
  decoderLayers : Vector (WhisperDecoderLayer (device := device) (dtype := dtype) cfg) cfg.decoderLayers
  decoderLayerNorm : LayerNorm (device := device) cfg.dModel dtype
  deriving TensorStruct

namespace WhisperModel

def init (cfg : WhisperConfig) (device : Device := .CPU) (dtype : DType := .Float32) : IO (WhisperModel (device := device) (dtype := dtype) cfg) := do
  let encoderConv1Weight ← initWeightFor (device := device) (dtype := dtype) #[cfg.dModel, cfg.numMelBins, 3] cfg.numMelBins
  let encoderConv1Bias ← initBiasFor (device := device) (dtype := dtype) #[cfg.dModel]
  let encoderConv2Weight ← initWeightFor (device := device) (dtype := dtype) #[cfg.dModel, cfg.dModel, 3] cfg.dModel
  let encoderConv2Bias ← initBiasFor (device := device) (dtype := dtype) #[cfg.dModel]
  let encoderPositionalEmbedding ← initWeightFor (device := device) (dtype := dtype) #[cfg.maxSourcePositions, cfg.dModel] cfg.dModel

  let encoderLayers ← Vector.ofFnM fun (_ : Fin cfg.encoderLayers) =>
    WhisperEncoderLayer.init (device := device) (dtype := dtype) cfg
  let encoderLayerNorm ← initLayerNorm (device := device) (dtype := dtype) cfg.dModel cfg.layerNormEps

  let decoderTokenEmbedding ← initWeightFor (device := device) (dtype := dtype) #[cfg.vocabSize, cfg.dModel] cfg.dModel
  let decoderPositionalEmbedding ← initWeightFor (device := device) (dtype := dtype) #[cfg.maxTargetPositions, cfg.dModel] cfg.dModel
  let decoderLayers ← Vector.ofFnM fun (_ : Fin cfg.decoderLayers) =>
    WhisperDecoderLayer.init (device := device) (dtype := dtype) cfg
  let decoderLayerNorm ← initLayerNorm (device := device) (dtype := dtype) cfg.dModel cfg.layerNormEps

  pure {
    encoderConv1Weight
    encoderConv1Bias
    encoderConv2Weight
    encoderConv2Bias
    encoderPositionalEmbedding
    encoderLayers
    encoderLayerNorm
    decoderTokenEmbedding
    decoderPositionalEmbedding
    decoderLayers
    decoderLayerNorm
  }

def encode {batch frames : Nat} {featureDType : DType}
    (m : WhisperModel (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.numMelBins, frames] })
    (hFrames : 0 < frames)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, WhisperConfig.conv2OutputSeq frames, cfg.dModel] }) := do
  if frames == 0 then
    throw <| IO.userError "Whisper encoder requires at least one input frame"
  let inputFeatures := Tensor.castLike m.encoderConv1Weight inputFeatures
  let x1 : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.dModel, frames] } :=
    Tensor.reshape
      (Tensor.gelu (Tensor.conv1dGroups inputFeatures m.encoderConv1Weight m.encoderConv1Bias 1 1 1 1))
      #[batch, cfg.dModel, frames]
      (by have : Shape.convLength frames 3 1 1 1 = frames := by unfold Shape.convLength; omega
          simp [this])
  let outSeq := WhisperConfig.conv2OutputSeq frames
  let ⟨hOut⟩ ← if h : outSeq ≤ cfg.maxSourcePositions then pure (PLift.up h) else
    throw <| IO.userError
      s!"Whisper encoder sequence {outSeq} exceeds max_source_positions {cfg.maxSourcePositions}"
  let x2 : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.dModel, outSeq] } :=
    Tensor.reshape
      (Tensor.gelu (Tensor.conv1dGroups x1 m.encoderConv2Weight m.encoderConv2Bias 2 1 1 1))
      #[batch, cfg.dModel, outSeq]
      (by have : Shape.convLength frames 3 2 1 1 = WhisperConfig.conv2OutputSeq frames := by
            unfold Shape.convLength WhisperConfig.conv2OutputSeq; omega
          simp +zetaDelta [this])
  let x2t : Tensor { dtype := dtype, device := device, shape := #[batch, outSeq, cfg.dModel] } := (Tensor.permute x2 #[0, 2, 1]).reshape #[batch, outSeq, cfg.dModel]
  let pos : Tensor { dtype := dtype, device := device, shape := #[outSeq, cfg.dModel] } := Tensor.slice m.encoderPositionalEmbedding 0 0 outSeq
  let posB : Tensor { dtype := dtype, device := device, shape := #[batch, outSeq, cfg.dModel] } :=
    Tensor.broadcastTo (Tensor.reshape pos #[1, outSeq, cfg.dModel]) #[batch, outSeq, cfg.dModel]
  let mut h : Tensor { dtype := dtype, device := device, shape := #[batch, outSeq, cfg.dModel] } := Tensor.add x2t posB
  for layer in m.encoderLayers do
    h := layer.forward h
  pure (m.encoderLayerNorm.forward3d h)

def decode {batch seq encSeq : Nat}
    (m : WhisperModel (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocabSize device)
    (encoderHidden : Tensor { dtype := dtype, device := device, shape := #[batch, encSeq, cfg.dModel] })
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] }) := do
  let ⟨hSeq⟩ ← if h : seq ≤ cfg.maxTargetPositions then pure (PLift.up h) else
    throw <| IO.userError
      s!"Whisper decoder sequence {seq} exceeds max_target_positions {cfg.maxTargetPositions}"
  let tokEmb : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] } := Tensor.embedding inputIds m.decoderTokenEmbedding
  let pos : Tensor { dtype := dtype, device := device, shape := #[seq, cfg.dModel] } := Tensor.slice m.decoderPositionalEmbedding 0 0 seq
  let posB : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] } :=
    Tensor.broadcastTo (Tensor.reshape pos #[1, seq, cfg.dModel]) #[batch, seq, cfg.dModel]
  let mut h : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.dModel] } := Tensor.add tokEmb posB
  for layer in m.decoderLayers do
    h := layer.forward h encoderHidden
  pure (m.decoderLayerNorm.forward3d h)

end WhisperModel

structure WhisperForConditionalGeneration (cfg : WhisperConfig) (dtype : DType := .Float32) where
  model : WhisperModel (device := device) (dtype := dtype) cfg
  projOut : Tensor { dtype := dtype, device := device, shape := #[cfg.vocabSize, cfg.dModel] }
  deriving TensorStruct

namespace WhisperForConditionalGeneration

/-- Per-layer precomputed cross-attention K/V for one encoded audio chunk. -/
structure LayerCrossCache (cfg : WhisperConfig) (batch encSeq : Nat) (dtype : DType := .Float32) where
  k : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.decoderAttentionHeads, encSeq, cfg.dModel / cfg.decoderAttentionHeads] }
  v : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.decoderAttentionHeads, encSeq, cfg.dModel / cfg.decoderAttentionHeads] }

/-- Per-layer self-attention KV cache for decoder incremental decode. -/
abbrev LayerKVCache (cfg : WhisperConfig) (batch cap len : Nat) (dtype : DType := .Float32) :=
  KVCache (device := device) batch cfg.decoderAttentionHeads (cfg.dModel / cfg.decoderAttentionHeads) cap len dtype

/-- Self-attention KV caches of every decoder layer, each holding `len` tokens. -/
abbrev SelfKVCaches (cfg : WhisperConfig) (batch cap len : Nat) (dtype : DType := .Float32) :=
  IndexedList (fun _ => LayerKVCache (device := device) cfg batch cap len dtype) 0 cfg.decoderLayers

/-- Cross-attention keys and values of every decoder layer for one encoded chunk. -/
abbrev CrossCaches (cfg : WhisperConfig) (batch encSeq : Nat) (dtype : DType := .Float32) :=
  IndexedList (fun _ => LayerCrossCache (device := device) cfg batch encSeq dtype) 0 cfg.decoderLayers

def init (cfg : WhisperConfig) (device : Device := .CPU) (dtype : DType := .Float32) : IO (WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg) := do
  let model ← WhisperModel.init (device := device) (dtype := dtype) cfg
  let projOut ← initWeightFor (device := device) (dtype := dtype) #[cfg.vocabSize, cfg.dModel] cfg.dModel
  pure { model, projOut }

def encode {batch frames : Nat} {featureDType : DType}
    (m : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputFeatures : Tensor { dtype := featureDType, device := device, shape := #[batch, cfg.numMelBins, frames] })
    (hFrames : 0 < frames)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, WhisperConfig.conv2OutputSeq frames, cfg.dModel] }) :=
  m.model.encode inputFeatures hFrames

def decode {batch seq encSeq : Nat}
    (m : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocabSize device)
    (encoderHidden : Tensor { dtype := dtype, device := device, shape := #[batch, encSeq, cfg.dModel] })
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.vocabSize] }) := do
  let hidden ← m.model.decode inputIds encoderHidden
  pure (Tensor.linear3d hidden m.projOut)

/-- Empty self-attention KV caches, each layer's with its own storage. -/
def allocSelfKVCachesIO (batch maxLen : Nat) (device : Device)
    [DType.ConstantSupported dtype device] (h : 0 < maxLen) :
    IO (SelfKVCaches (device := device) cfg batch maxLen 0 dtype) :=
  IndexedList.ofFnM (fun _ => KVCache.allocIO batch cfg.decoderAttentionHeads
    (cfg.dModel / cfg.decoderAttentionHeads) maxLen device dtype h) 0 cfg.decoderLayers

/-- Cross-attention keys and values of every decoder layer for an encoded chunk. -/
def precomputeCrossCaches {batch encSeq : Nat}
    (m : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (encoderHidden : Tensor { dtype := dtype, device := device, shape := #[batch, encSeq, cfg.dModel] })
    : CrossCaches (device := device) cfg batch encSeq dtype :=
  IndexedList.ofFnIn fun i hi =>
    let (k, v) := (m.model.decoderLayers[i]'(by omega)).encoderAttn.projectKV cfg.decoderHeadsDivide encoderHidden
    { k, v }

/-- The logits after a block of `n` tokens at positions `[len, len + n)`, whose
keys and values extend `selfCaches`, attending `crossCaches`. -/
def decodeWithCache {batch n encSeq cap len : Nat}
    (m : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tokenIds : Indices #[batch, n] cfg.vocabSize device)
    (crossCaches : CrossCaches (device := device) cfg batch encSeq dtype)
    (selfCaches : SelfKVCaches (device := device) cfg batch cap len dtype)
    (fits : len + n ≤ cap) (hcap : cap ≤ cfg.maxTargetPositions) (hn : 0 < n := by omega)
    : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.vocabSize] } ×
      SelfKVCaches (device := device) cfg batch cap (len + n) dtype :=
  let tokEmb : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.dModel] } :=
    Tensor.embedding tokenIds m.model.decoderTokenEmbedding
  let pos : Tensor { dtype := dtype, device := device, shape := #[n, cfg.dModel] } :=
    m.model.decoderPositionalEmbedding.slice 0 len n (by simp) (by simp; omega)
  let posB : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.dModel] } :=
    Tensor.broadcastTo (Tensor.reshape pos #[1, n, cfg.dModel]) #[batch, n, cfg.dModel]
  let step (i : Nat) (hi : 0 ≤ i ∧ i < 0 + cfg.decoderLayers)
      (cache : LayerKVCache (device := device) cfg batch cap len dtype) :
      StateM (Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.dModel] })
        (LayerKVCache (device := device) cfg batch cap (len + n) dtype) := do
    let cross := crossCaches.get i (by omega)
    let (h, cache) := (m.model.decoderLayers[i]'(by omega)).forwardCached (← get) cross.k cross.v cache fits
    set h
    pure cache
  let (selfCaches, h) := (selfCaches.mapMIn step).run (Tensor.add tokEmb posB)
  let hidden : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.dModel] } :=
    m.model.decoderLayerNorm.forward3d h
  let last : Tensor { dtype := dtype, device := device, shape := #[batch, 1, cfg.dModel] } :=
    Tensor.slice hidden 1 (n - 1) 1
  ((Tensor.linear3d last m.projOut).reshape #[batch, cfg.vocabSize], selfCaches)

end WhisperForConditionalGeneration

end Tyr.Whisper
