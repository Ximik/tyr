/-
  Tyr/Model/Gemma4/Multimodal.lean

  Gemma 4 multimodal path for Tyr:
  - Gemma 4 vision patch embedder + 2D RoPE encoder + spatial pooler
  - Gemma 4 multimodal projection into text hidden size
  - Placeholder-based fusion into prompt embeddings

  This follows the public Hugging Face Gemma 4 reference architecture for the
  image tower and projector. Tyr currently preprocesses images one at a time
  and concatenates their soft tokens, instead of batching padded patch tensors.
-/
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.Core
import Tyr.Core.TensorStruct.Derive
import Tyr.Model.Gemma4.Model
import Tyr.Model.Gemma4.VLConfig
import Tyr.Core.Typed.Indices

namespace Tyr.Gemma4

variable {device : Device} {dtype visionDType projectorDType inputDType : DType}
variable [DType.RealFloating dtype] [DType.RealFloating visionDType]
variable [DType.RealFloating projectorDType] [DType.RealFloating inputDType]
variable [DType.ConstantSupported dtype device]

open Tyr
open Tyr.Inference

abbrev ImagePatchGrid (cfg : VLConfig) (dtype : DType := .Float32) :=
  Sigma (fun patchRows =>
    Sigma (fun patchCols =>
      Tensor { device := device, shape := #[patchRows, patchCols, VisionConfig.patchDim cfg.vision_config], dtype := dtype }))

abbrev ImageFeatures (cfg : VLConfig) (dtype : DType := .Float32) :=
  Sigma (fun n => Tensor { device := device, shape := #[n, cfg.text_config.hidden_size], dtype := dtype })

abbrev PerLayerInputs (cfg : VLConfig) (batch seq : Nat) (dtype : DType := .Float32) :=
  Option (Tensor { device := device, shape := #[batch, seq, cfg.text_config.num_hidden_layers, cfg.text_config.hidden_size_per_layer_input], dtype := dtype })

private def clampMin {s : Shape} (x : Tensor { device := device, shape := s, dtype := dtype }) (lo : Float) : Tensor { device := device, shape := s, dtype := dtype } :=
  Tensor.clampFloat x lo (Float.ofBits 0x7ff0000000000000)

private def clampMax {s : Shape} (x : Tensor { device := device, shape := s, dtype := dtype }) (hi : Float) : Tensor { device := device, shape := s, dtype := dtype } :=
  Tensor.clampFloat x (Float.ofBits 0xfff0000000000000) hi

private def clampRange {s : Shape}
    (x : Tensor { device := device, shape := s, dtype := dtype })
    (lo? : Option Float := none)
    (hi? : Option Float := none)
    : Tensor { device := device, shape := s, dtype := dtype } :=
  let x1 :=
    match lo? with
    | some lo => clampMin x lo
    | none => x
  match hi? with
  | some hi => clampMax x1 hi
  | none => x1

private def countMask2d {batch seq : Nat} (mask : Tensor { device := device, shape := #[batch, seq], dtype := .Bool }) : IO Nat := do
  let row : Tensor { device := device, shape := #[batch], dtype := .Int64 } := Tensor.reshape (Tensor.sumDim (Tensor.toInt64 mask) 1 false) #[batch]
  let counts := Tensor.toUInt64Array row
  pure (counts.foldl (· + ·.toNat) 0)

private def positionIds (patchRows patchCols : Nat) :
    Indices #[patchRows * patchCols] patchCols .CPU × Indices #[patchRows * patchCols] patchRows .CPU :=
  ( Indices.ofFn fun i => ⟨i.val % patchCols, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by
        have := i.isLt; simp [h] at this)⟩
  , Indices.ofFn fun i => ⟨i.val / patchCols, Nat.div_lt_of_lt_mul (lt_of_lt_of_eq i.isLt (Nat.mul_comm _ _))⟩ )

private def apply2dRotaryEmb {nHead quarter : Nat}
    (patchRows patchCols : Nat)
    (x : Tensor { device := device, shape := #[1, patchRows * patchCols, nHead, 4 * quarter], dtype := dtype })
    (ropeTheta : Float)
    : Tensor { device := device, shape := #[1, patchRows * patchCols, nHead, 4 * quarter], dtype := dtype } :=
  let tokens := patchRows * patchCols
  let xPart : Tensor { device := device, shape := #[1, tokens, nHead, 2 * quarter], dtype := dtype } := Tensor.slice x 3 0 (2 * quarter)
  let yPart : Tensor { device := device, shape := #[1, tokens, nHead, 2 * quarter], dtype := dtype } := Tensor.slice x 3 (2 * quarter) (2 * quarter)
  let (xIdsCpu, yIdsCpu) := positionIds patchRows patchCols
  let (xCosTable, xSinTable) := Tensor.rotaryFreqs patchCols quarter ropeTheta x.device
  let (yCosTable, ySinTable) := Tensor.rotaryFreqs patchRows quarter ropeTheta x.device
  let xIds := xIdsCpu.to device
  let yIds := yIdsCpu.to device
  let xCos : Tensor { device := device, shape := #[tokens, quarter], dtype := .Float32 } := Tensor.embedding1d xIds xCosTable
  let xSin : Tensor { device := device, shape := #[tokens, quarter], dtype := .Float32 } := Tensor.embedding1d xIds xSinTable
  let yCos : Tensor { device := device, shape := #[tokens, quarter], dtype := .Float32 } := Tensor.embedding1d yIds yCosTable
  let ySin : Tensor { device := device, shape := #[tokens, quarter], dtype := .Float32 } := Tensor.embedding1d yIds ySinTable
  let xRot := Tensor.applyRotary xPart xCos xSin
  let yRot := Tensor.applyRotary yPart yCos ySin
  have hQuarters : 2 * quarter + 2 * quarter = 4 * quarter := by omega
  (Tensor.cat xRot yRot 3).reshape #[1, tokens, nHead, 4 * quarter] (by simp [hQuarters])

private def replaceTokenId {batch seq vocab : Nat}
    (inputIds : Indices #[batch, seq] vocab device)
    (fromId toId : Fin vocab)
    : Indices #[batch, seq] vocab device :=
  Indices.whereSelect (inputIds.eq fromId) (Indices.full #[batch, seq] toId device) inputIds

private theorem padBound {pad : Option UInt32} {vocab : Nat}
    (h : pad.all (·.toNat < vocab) = true) (hp : pad.isSome = true) : (pad.get hp).toNat < vocab := by
  cases pad with
  | none => cases hp
  | some p => simpa using h

private def padIndex (cfg : VLConfig) : Fin cfg.text_config.vocab_size :=
  ⟨_, padBound cfg.text_config.tokenIdsInVocab.1 cfg.padPresent⟩

private def imageIndex (cfg : VLConfig) : Fin cfg.text_config.vocab_size :=
  ⟨cfg.image_token_id.toNat, cfg.tokenIdsInVocab.2.1⟩

/-- Optional clipped linear used by small Gemma 4 vision towers. -/
structure Gemma4VisionLinear (outDim inDim : Nat) (dtype : DType := .Float32) where
  weight : Tensor { device := device, shape := #[outDim, inDim], dtype := dtype }
  input_min : Option Float := none
  input_max : Option Float := none
  output_min : Option Float := none
  output_max : Option Float := none
  deriving TensorStruct

namespace Gemma4VisionLinear

def forward2d {tokens outDim inDim : Nat}
    (m : Gemma4VisionLinear (dtype := dtype) (device := device) outDim inDim)
    (x : Tensor { device := device, shape := #[tokens, inDim], dtype := inputDType })
    : Tensor { device := device, shape := #[tokens, outDim], dtype := dtype } :=
  let x' := clampRange (Tensor.castLike m.weight x) m.input_min m.input_max
  let y := Tensor.linear x' m.weight
  clampRange y m.output_min m.output_max

end Gemma4VisionLinear

structure Gemma4VisionPatchEmbedder (cfg : VLConfig) (dtype : DType := .Float32) where
  input_proj : Gemma4VisionLinear (dtype := dtype) (device := device) cfg.vision_config.hidden_size (VisionConfig.patchDim cfg.vision_config)
  position_embedding_table : Tensor { device := device, shape := #[2, cfg.vision_config.position_embedding_size, cfg.vision_config.hidden_size], dtype := .Float32 }
  deriving TensorStruct

namespace Gemma4VisionPatchEmbedder

def forward {patchRows patchCols : Nat}
    (cfg : VLConfig)
    (m : Gemma4VisionPatchEmbedder (dtype := dtype) (device := device) cfg)
    (patchGrid : Tensor { device := device, shape := #[patchRows, patchCols, VisionConfig.patchDim cfg.vision_config], dtype := inputDType })
    (hGrid : patchRows ≤ cfg.vision_config.position_embedding_size ∧ patchCols ≤ cfg.vision_config.position_embedding_size)
    : Tensor { device := device, shape := #[patchRows * patchCols, cfg.vision_config.hidden_size], dtype := .Float32 } :=
  let tokens := patchRows * patchCols
  let flat : Tensor { device := device, shape := #[tokens, VisionConfig.patchDim cfg.vision_config], dtype := inputDType } :=
    Tensor.reshape patchGrid #[tokens, VisionConfig.patchDim cfg.vision_config]
  let flat := Tensor.mulScalar (Tensor.addScalar flat (-0.5)) 2.0
  let hidden : Tensor { device := device, shape := #[tokens, cfg.vision_config.hidden_size], dtype := dtype } := m.input_proj.forward2d flat
  let xTable : Tensor { device := device, shape := #[cfg.vision_config.position_embedding_size, cfg.vision_config.hidden_size], dtype := .Float32 } :=
    Tensor.reshape (Tensor.slice m.position_embedding_table 0 0 1)
      #[cfg.vision_config.position_embedding_size, cfg.vision_config.hidden_size]
  let yTable : Tensor { device := device, shape := #[cfg.vision_config.position_embedding_size, cfg.vision_config.hidden_size], dtype := .Float32 } :=
    Tensor.reshape (Tensor.slice m.position_embedding_table 0 1 1)
      #[cfg.vision_config.position_embedding_size, cfg.vision_config.hidden_size]
  let (xIdsCpu, yIdsCpu) := positionIds patchRows patchCols
  let xIds := (xIdsCpu.to device).widen hGrid.2
  let yIds := (yIdsCpu.to device).widen hGrid.1
  let xPos : Tensor { device := device, shape := #[tokens, cfg.vision_config.hidden_size], dtype := .Float32 } := Tensor.embedding1d xIds xTable
  let yPos : Tensor { device := device, shape := #[tokens, cfg.vision_config.hidden_size], dtype := .Float32 } := Tensor.embedding1d yIds yTable
  Tensor.add (Tensor.add (Tensor.toFloat32 hidden) xPos) yPos

end Gemma4VisionPatchEmbedder

structure Gemma4VisionMLP (cfg : VisionConfig) (dtype : DType := .Float32) where
  gate_proj : Gemma4VisionLinear (dtype := dtype) (device := device) cfg.intermediate_size cfg.hidden_size
  up_proj : Gemma4VisionLinear (dtype := dtype) (device := device) cfg.intermediate_size cfg.hidden_size
  down_proj : Gemma4VisionLinear (dtype := dtype) (device := device) cfg.hidden_size cfg.intermediate_size
  deriving TensorStruct

namespace Gemma4VisionMLP

def forward {tokens : Nat}
    (cfg : VisionConfig)
    (m : Gemma4VisionMLP (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := inputDType })
    : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
  let gate : Tensor { device := device, shape := #[tokens, cfg.intermediate_size], dtype := dtype } := m.gate_proj.forward2d x
  let up : Tensor { device := device, shape := #[tokens, cfg.intermediate_size], dtype := dtype } := m.up_proj.forward2d x
  m.down_proj.forward2d (Tensor.mul (Tensor.geluTanh gate) up)

end Gemma4VisionMLP

structure Gemma4VisionAttention (cfg : VisionConfig) (dtype : DType := .Float32) where
  q_proj : Gemma4VisionLinear (dtype := dtype) (device := device) cfg.hidden_size cfg.hidden_size
  k_proj : Gemma4VisionLinear (dtype := dtype) (device := device) cfg.hidden_size cfg.hidden_size
  v_proj : Gemma4VisionLinear (dtype := dtype) (device := device) cfg.hidden_size cfg.hidden_size
  o_proj : Gemma4VisionLinear (dtype := dtype) (device := device) cfg.hidden_size cfg.hidden_size
  q_norm : Gemma4RMSNorm (device := device) cfg.head_dim
  k_norm : Gemma4RMSNorm (device := device) cfg.head_dim
  deriving TensorStruct

namespace Gemma4VisionAttention

def forward {patchRows patchCols : Nat}
    (cfg : VisionConfig)
    (m : Gemma4VisionAttention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[patchRows * patchCols, cfg.hidden_size], dtype := inputDType })
    : Tensor { device := device, shape := #[patchRows * patchCols, cfg.hidden_size], dtype := dtype } :=
  let tokens := patchRows * patchCols
  let q0 : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } := m.q_proj.forward2d x
  let k0 : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } := m.k_proj.forward2d x
  let v0 : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } := m.v_proj.forward2d x

  let q1 : Tensor { device := device, shape := #[1, tokens, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape q0 #[1, tokens, cfg.num_attention_heads, cfg.head_dim] (by simp [Nat.mul_assoc, Gemma4VisionConfig.head_dim, cfg.queryHeadsSplit])
  let k1 : Tensor { device := device, shape := #[1, tokens, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape k0 #[1, tokens, cfg.num_key_value_heads, cfg.head_dim] (by simp [Nat.mul_assoc, Gemma4VisionConfig.head_dim, cfg.keyValueHeadsSplit])
  let v1 : Tensor { device := device, shape := #[1, tokens, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape v0 #[1, tokens, cfg.num_key_value_heads, cfg.head_dim] (by simp [Nat.mul_assoc, Gemma4VisionConfig.head_dim, cfg.keyValueHeadsSplit])

  let q2 := m.q_norm.forward4d q1
  let k2 := m.k_norm.forward4d k1
  let v2 := rmsNormNoScale4d v1 cfg.rms_norm_eps

  let q3 : Tensor { device := device, shape := #[1, tokens, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } :=
    apply2dRotaryEmb patchRows patchCols q2 cfg.rope_theta
  let k3 : Tensor { device := device, shape := #[1, tokens, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    apply2dRotaryEmb patchRows patchCols k2 cfg.rope_theta

  let qh : Tensor { device := device, shape := #[1, cfg.num_attention_heads, tokens, cfg.head_dim], dtype := dtype } :=
    Tensor.mulScalar (transposeAttention q3) (Float.sqrt cfg.head_dim.toFloat)
  let kh : Tensor { device := device, shape := #[1, cfg.num_key_value_heads, tokens, cfg.head_dim], dtype := dtype } := transposeAttention k3
  let vh : Tensor { device := device, shape := #[1, cfg.num_key_value_heads, tokens, cfg.head_dim], dtype := dtype } := transposeAttention v2
  let attn : Tensor { device := device, shape := #[1, cfg.num_attention_heads, tokens, cfg.head_dim], dtype := dtype } :=
    Tensor.attentionGQA qh kh vh false true (_heads := .ofDvd cfg.kvHeadsDivide)
  let out : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
    Tensor.reshape (transposeAttention attn) #[tokens, cfg.hidden_size] (by simp [Nat.mul_assoc, Gemma4VisionConfig.head_dim, cfg.queryHeadsSplit])
  m.o_proj.forward2d out

end Gemma4VisionAttention

structure Gemma4VisionBlock (cfg : VisionConfig) (dtype : DType := .Float32) where
  input_layernorm : Gemma4RMSNorm (device := device) cfg.hidden_size
  post_attention_layernorm : Gemma4RMSNorm (device := device) cfg.hidden_size
  pre_feedforward_layernorm : Gemma4RMSNorm (device := device) cfg.hidden_size
  post_feedforward_layernorm : Gemma4RMSNorm (device := device) cfg.hidden_size
  self_attn : Gemma4VisionAttention (dtype := dtype) (device := device) cfg
  mlp : Gemma4VisionMLP (dtype := dtype) (device := device) cfg
  deriving TensorStruct

namespace Gemma4VisionBlock

def forward {patchRows patchCols : Nat}
    (cfg : VisionConfig)
    (m : Gemma4VisionBlock (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[patchRows * patchCols, cfg.hidden_size], dtype := .Float32 })
    : Tensor { device := device, shape := #[patchRows * patchCols, cfg.hidden_size], dtype := .Float32 } :=
  let h1 := m.input_layernorm.forward2d x
  let attn := m.self_attn.forward (patchRows := patchRows) (patchCols := patchCols) cfg h1
  let h2 := Tensor.add x (Tensor.toFloat32 (m.post_attention_layernorm.forward2d attn))
  let h3 := m.pre_feedforward_layernorm.forward2d h2
  let mlp := m.mlp.forward cfg h3
  Tensor.add h2 (Tensor.toFloat32 (m.post_feedforward_layernorm.forward2d mlp))

end Gemma4VisionBlock

structure Gemma4VisionModel (cfg : VLConfig) (dtype : DType := .Float32) where
  patch_embedder : Gemma4VisionPatchEmbedder (dtype := dtype) (device := device) cfg
  blocks : Vector (Gemma4VisionBlock (dtype := dtype) (device := device) cfg.vision_config) cfg.vision_config.num_hidden_layers
  std_bias : Option (Tensor { device := device, shape := #[cfg.vision_config.hidden_size], dtype := .Float32 }) := none
  std_scale : Option (Tensor { device := device, shape := #[cfg.vision_config.hidden_size], dtype := .Float32 }) := none
  deriving TensorStruct

namespace Gemma4VisionModel

private def poolFeatures {patchRows patchCols : Nat}
    (cfg : VLConfig)
    (x : Tensor { device := device, shape := #[patchRows * patchCols, cfg.vision_config.hidden_size], dtype := .Float32 })
    : Tensor { device := device, shape := #[(patchRows / cfg.vision_config.pooling_kernel_size) * (patchCols / cfg.vision_config.pooling_kernel_size),
        cfg.vision_config.hidden_size], dtype := .Float32 } :=
  let pool := cfg.vision_config.pooling_kernel_size
  let pooledRows := patchRows / pool
  let pooledCols := patchCols / pool
  let xGrid : Tensor { device := device, shape := #[1, patchRows, patchCols, cfg.vision_config.hidden_size], dtype := .Float32 } :=
    Tensor.reshape x #[1, patchRows, patchCols, cfg.vision_config.hidden_size]
  let xNchw : Tensor { device := device, shape := #[1, cfg.vision_config.hidden_size, patchRows, patchCols], dtype := .Float32 } := (Tensor.permute xGrid #[0, 3, 1, 2]).reshape #[1, cfg.vision_config.hidden_size, patchRows, patchCols]
  let pooled : Tensor { device := device, shape := #[1, cfg.vision_config.hidden_size, pooledRows, pooledCols], dtype := .Float32 } :=
    avgPool2d xNchw pool
  let pooledNhwc : Tensor { device := device, shape := #[1, pooledRows, pooledCols, cfg.vision_config.hidden_size], dtype := .Float32 } :=
    (Tensor.permute pooled #[0, 2, 3, 1]).reshape #[1, pooledRows, pooledCols, cfg.vision_config.hidden_size]
  Tensor.mulScalar
    (Tensor.reshape pooledNhwc #[pooledRows * pooledCols, cfg.vision_config.hidden_size])
    (Float.sqrt cfg.vision_config.hidden_size.toFloat)

def forward {patchRows patchCols : Nat}
    (cfg : VLConfig)
    (m : Gemma4VisionModel (dtype := dtype) (device := device) cfg)
    (patchGrid : Tensor { device := device, shape := #[patchRows, patchCols, VisionConfig.patchDim cfg.vision_config], dtype := inputDType })
    (hGrid : patchRows ≤ cfg.vision_config.position_embedding_size ∧ patchCols ≤ cfg.vision_config.position_embedding_size)
    : Tensor { device := device, shape := #[(patchRows / cfg.vision_config.pooling_kernel_size) * (patchCols / cfg.vision_config.pooling_kernel_size),
        cfg.vision_config.hidden_size], dtype := .Float32 } :=
  Id.run do
    let mut hidden := m.patch_embedder.forward cfg patchGrid hGrid
    for blk in m.blocks do
      hidden := blk.forward (patchRows := patchRows) (patchCols := patchCols) cfg.vision_config hidden
    let pooled := poolFeatures cfg hidden
    match m.std_bias, m.std_scale with
    | some bias, some scale =>
      let nTok := (patchRows / cfg.vision_config.pooling_kernel_size) * (patchCols / cfg.vision_config.pooling_kernel_size)
      let bias : Tensor { device := device, shape := #[nTok, cfg.vision_config.hidden_size], dtype := .Float32 } :=
        Tensor.broadcastTo (Tensor.reshape bias #[1, cfg.vision_config.hidden_size]) #[nTok, cfg.vision_config.hidden_size]
      let scale : Tensor { device := device, shape := #[nTok, cfg.vision_config.hidden_size], dtype := .Float32 } :=
        Tensor.broadcastTo (Tensor.reshape scale #[1, cfg.vision_config.hidden_size]) #[nTok, cfg.vision_config.hidden_size]
      Tensor.mul (Tensor.sub pooled bias) scale
    | _, _ =>
      pooled

end Gemma4VisionModel

structure Gemma4MultimodalEmbedder (cfg : VLConfig) (dtype : DType := .Float32) where
  embedding_projection : Tensor { device := device, shape := #[cfg.text_config.hidden_size, cfg.vision_config.hidden_size], dtype := dtype }
  deriving TensorStruct

namespace Gemma4MultimodalEmbedder

def forward {tokens : Nat}
    (cfg : VLConfig)
    (m : Gemma4MultimodalEmbedder (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[tokens, cfg.vision_config.hidden_size], dtype := inputDType })
    : Tensor { device := device, shape := #[tokens, cfg.text_config.hidden_size], dtype := dtype } :=
  let normalized := rmsNormNoScale2d inputsEmbeds cfg.text_config.rms_norm_eps
  Tensor.linear (normalized.castDType dtype) m.embedding_projection

end Gemma4MultimodalEmbedder

structure Gemma4ForConditionalGeneration (cfg : VLConfig) (dtype : DType := .Float32)
    (visionDType : DType := .Float32) (projectorDType : DType := .Float32) where
  vision_tower : Gemma4VisionModel (dtype := visionDType) (device := device) cfg
  embed_vision : Gemma4MultimodalEmbedder (dtype := projectorDType) (device := device) cfg
  language_model : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg.text_config
  deriving TensorStruct

namespace Gemma4ForConditionalGeneration

/-- Whether a patch grid fits the vision position table. -/
def gridFits (cfg : VLConfig) (patchRows patchCols : Nat) :
    IO (PLift (patchRows ≤ cfg.vision_config.position_embedding_size ∧ patchCols ≤ cfg.vision_config.position_embedding_size)) :=
  if h : patchRows ≤ cfg.vision_config.position_embedding_size ∧ patchCols ≤ cfg.vision_config.position_embedding_size then
    pure (PLift.up h)
  else
    throw <| IO.userError
      s!"Gemma4 patch grid {patchRows}×{patchCols} exceeds the {cfg.vision_config.position_embedding_size} vision positions"

def getImageFeatures {patchRows patchCols : Nat}
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (patchGrid : Tensor { device := device, shape := #[patchRows, patchCols, VisionConfig.patchDim cfg.vision_config], dtype := inputDType })
    (hGrid : patchRows ≤ cfg.vision_config.position_embedding_size ∧ patchCols ≤ cfg.vision_config.position_embedding_size := by
      constructor <;> first | exact of_decide_eq_true rfl | omega)
    : Tensor { device := device, shape := #[(patchRows / cfg.vision_config.pooling_kernel_size) * (patchCols / cfg.vision_config.pooling_kernel_size),
        cfg.text_config.hidden_size], dtype := projectorDType } :=
  let visionFeatures := m.vision_tower.forward cfg patchGrid hGrid
  m.embed_vision.forward cfg visionFeatures

def getImageFeaturesMany
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (images : Array (ImagePatchGrid (dtype := inputDType) (device := device) cfg))
    : IO (Option (ImageFeatures (dtype := projectorDType) (device := device) cfg)) := do
  let mut acc? : Option (ImageFeatures (dtype := projectorDType) (device := device) cfg) := none
  for img in images do
    match img with
    | ⟨patchRows, ⟨patchCols, patchGrid⟩⟩ =>
      let nTok := (patchRows / cfg.vision_config.pooling_kernel_size) * (patchCols / cfg.vision_config.pooling_kernel_size)
      let ⟨hGrid⟩ ← gridFits cfg patchRows patchCols
      let feats : Tensor { device := device, shape := #[nTok, cfg.text_config.hidden_size], dtype := projectorDType } := getImageFeatures cfg m patchGrid hGrid
      acc? :=
        match acc? with
        | none =>
          some ⟨nTok, feats⟩
        | some ⟨nPrev, prev⟩ =>
          some ⟨nPrev + nTok, Tensor.cat prev feats 0⟩
  pure acc?

def repeatFeaturesForBatch {batch tokens : Nat}
    (cfg : VLConfig)
    (features : Tensor { device := device, shape := #[tokens, cfg.text_config.hidden_size], dtype := projectorDType })
    : ImageFeatures (dtype := projectorDType) (device := device) cfg :=
  Id.run do
    if batch <= 1 then
      return ⟨tokens, features⟩
    let repeated := Tensor.broadcastTo (features.reshape #[1, tokens, cfg.text_config.hidden_size])
      #[batch, tokens, cfg.text_config.hidden_size]
    return ⟨batch * tokens, repeated.reshape #[batch * tokens, cfg.text_config.hidden_size]⟩

private def scatterFeaturesIntoToken {batch seq hidden featTokens vocab : Nat}
    (inputIds : Indices #[batch, seq] vocab device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, hidden], dtype := dtype })
    (tokenId : Fin vocab)
    (features : Tensor { device := device, shape := #[featTokens, hidden], dtype := projectorDType })
    : IO (Tensor { device := device, shape := #[batch, seq, hidden], dtype := dtype }) := do
  let tokenMask2d : Tensor { device := device, shape := #[batch, seq], dtype := .Bool } := inputIds.eq tokenId
  let nTokens ← countMask2d tokenMask2d
  if nTokens != featTokens then
    throw <| IO.userError
      s!"Gemma4 placeholder token count mismatch for token={tokenId}: ids={nTokens} features={featTokens}"
  let tokenMask : Tensor { device := device, shape := #[batch, seq, hidden], dtype := .Bool } :=
    Tensor.broadcastTo (Tensor.reshape tokenMask2d #[batch, seq, 1]) #[batch, seq, hidden]
  let flat := Tensor.reshape features #[featTokens * hidden]
  if h : projectorDType = dtype then
    pure (Tensor.maskedScatter inputsEmbeds tokenMask (h ▸ flat))
  else
    throw <| IO.userError s!"Gemma4 feature dtype {projectorDType} differs from text dtype {dtype}"

private def buildInputEmbedsWithFeatures {batch seq : Nat}
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    (imageFeatures : Option (ImageFeatures (dtype := projectorDType) (device := device) cfg) := none)
    : IO (Tensor { device := device, shape := #[batch, seq, cfg.text_config.hidden_size], dtype := dtype } × PerLayerInputs (dtype := dtype) (device := device) cfg batch seq) := do
  let llmInputIds : Indices #[batch, seq] cfg.text_config.vocab_size device := replaceTokenId inputIds (imageIndex cfg) (padIndex cfg)
  let llmInputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.text_config.hidden_size], dtype := dtype } :=
    m.language_model.embedTokens cfg.text_config llmInputIds
  let embeds ←
    match imageFeatures with
    | some ⟨_n, feats⟩ =>
      scatterFeaturesIntoToken
        (inputIds := inputIds)
        (inputsEmbeds := llmInputsEmbeds)
        (imageIndex cfg)
        feats
    | none => pure llmInputsEmbeds
  pure (embeds, Gemma4Model.computePerLayerInputs cfg.text_config m.language_model.model llmInputIds embeds)

private def buildVisionBidirectionalPrefillMasks {batch seq : Nat}
    (cfg : VLConfig)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    : IO (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }) := do
  let padId := cfg.text_config.pad_token_id.get cfg.padPresent
  let slidingWindow := cfg.text_config.sliding_window
  let mut slidingFlat : Array Int64 := #[]
  let mut fullFlat : Array Int64 := #[]

  for hb : b in [:batch] do
    let row2 : Tensor { device := device, shape := #[1, seq], dtype := .Int64 } :=
      Tensor.slice inputIds.toTensor 0 b 1 (_bounds := by have := hb.upper; simp at this ⊢; omega)
    let row1 : Tensor { device := device, shape := #[seq], dtype := .Int64 } := Tensor.reshape row2 #[seq]
    let ids := Tensor.toUInt64Array row1
    let mut groupIds : Array Int64 := Array.replicate ids.size (-1)
    let mut nextGroup : Int64 := 0

    for i in [:ids.size] do
      let tok := ids[i]!
      if tok == cfg.image_token_id.toUInt64 then
        let prevIsImage :=
          i > 0 && ids[i - 1]! == cfg.image_token_id.toUInt64
        if prevIsImage then
          groupIds := groupIds.set! i (nextGroup - 1)
        else
          groupIds := groupIds.set! i nextGroup
          nextGroup := nextGroup + 1

    for q in [:ids.size] do
      let qTok := ids[q]!
      let qValid := qTok != padId.toUInt64
      let qGroup := groupIds[q]!
      for k in [:ids.size] do
        let kTok := ids[k]!
        let kValid := kTok != padId.toUInt64
        let sameVisionGroup := qGroup >= 0 && qGroup == groupIds[k]!
        let causal := qValid && kValid && k <= q
        fullFlat := fullFlat.push (if causal then 1 else 0)
        let sliding := qValid && kValid && q < k + slidingWindow && (k <= q || sameVisionGroup)
        slidingFlat := slidingFlat.push (if sliding then 1 else 0)

  let slidingMask ← IO.ofExcept (Tensor.fromInt64ArrayAs? slidingFlat #[batch, seq, seq])
  let fullMask ← IO.ofExcept (Tensor.fromInt64ArrayAs? fullFlat #[batch, seq, seq])
  pure (slidingMask.to device, fullMask.to device)

private def bidirectionalVisionPrefillMasks? {batch seq : Nat}
    (cfg : VLConfig)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    : IO (Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 })) := do
  if cfg.text_config.use_bidirectional_attention == "vision" then
    some <$> buildVisionBidirectionalPrefillMasks cfg inputIds
  else
    pure none

def forwardText {batch seq : Nat}
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    : Tensor { device := device, shape := #[batch, seq, cfg.text_config.vocab_size], dtype := dtype } :=
  m.language_model.forward cfg.text_config inputIds

def forwardWithImageFeatures {batch seq featTokens : Nat}
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    (imageFeatures : Tensor { device := device, shape := #[featTokens, cfg.text_config.hidden_size], dtype := projectorDType })
    : IO (Tensor { device := device, shape := #[batch, seq, cfg.text_config.vocab_size], dtype := dtype }) := do
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let (inputsEmbeds, perLayerInputs) ←
    buildInputEmbedsWithFeatures cfg m inputIds (some ⟨featTokens, imageFeatures⟩)
  match (← bidirectionalVisionPrefillMasks? cfg inputIds) with
  | some (slidingMask, fullMask) =>
    pure <|
      m.language_model.forwardEmbedsWithPerLayerInputsBidirectionalVision
        cfg.text_config
        inputsEmbeds
        perLayerInputs
        slidingMask
        fullMask
  | none =>
    pure <|
      m.language_model.forwardEmbedsWithPerLayerInputs
        cfg.text_config
        inputsEmbeds
        perLayerInputs

def generate {batch seq : Nat}
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (imageFeatures : Option (ImageFeatures (dtype := projectorDType) (device := device) cfg) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.text_config.vocab_size device)) := do
  let (inputsEmbeds, perLayerInputs) ← buildInputEmbedsWithFeatures cfg m inputIds imageFeatures
  let prefillMasks ← bidirectionalVisionPrefillMasks? cfg inputIds
  m.language_model.generateFromEmbedsWithPerLayerInputs
    cfg.text_config
    inputIds
    inputsEmbeds
    perLayerInputs
    maxNewTokens
    strategy
    eosTokenIds
    prefillMasks

/-- Logits of feeding `forced` through the KV cache after the prompt, with the
    image features injected at their placeholder tokens. -/
def forcedLogits {batch seq steps : Nat}
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    (forced : Indices #[batch, steps] cfg.text_config.vocab_size device)
    (imageFeatures : Option (ImageFeatures (dtype := projectorDType) (device := device) cfg) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.text_config.vocab_size], dtype := dtype }) := do
  let (inputsEmbeds, perLayerInputs) ← buildInputEmbedsWithFeatures cfg m inputIds imageFeatures
  let prefillMasks ← bidirectionalVisionPrefillMasks? cfg inputIds
  m.language_model.forcedLogitsFromEmbedsWithPerLayerInputs cfg.text_config inputsEmbeds perLayerInputs forced
    prefillMasks

/-- `forcedLogits` with each forced token a decode step, the path `generate`
    takes. -/
def forcedLogitsByStep {batch seq steps : Nat}
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    (forced : Indices #[batch, steps] cfg.text_config.vocab_size device)
    (imageFeatures : Option (ImageFeatures (dtype := projectorDType) (device := device) cfg) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.text_config.vocab_size], dtype := dtype }) := do
  let (inputsEmbeds, perLayerInputs) ← buildInputEmbedsWithFeatures cfg m inputIds imageFeatures
  let prefillMasks ← bidirectionalVisionPrefillMasks? cfg inputIds
  m.language_model.forcedLogitsByStepFromEmbedsWithPerLayerInputs cfg.text_config inputsEmbeds perLayerInputs forced
    prefillMasks

def generateStream {batch seq : Nat}
    (cfg : VLConfig)
    (m : Gemma4ForConditionalGeneration (visionDType := visionDType) (projectorDType := projectorDType) (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.text_config.vocab_size device)
    (onStep : StreamCallback (device := device) batch cfg.text_config.vocab_size)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (imageFeatures : Option (ImageFeatures (dtype := projectorDType) (device := device) cfg) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.text_config.vocab_size device)) := do
  let (inputsEmbeds, perLayerInputs) ← buildInputEmbedsWithFeatures cfg m inputIds imageFeatures
  let prefillMasks ← bidirectionalVisionPrefillMasks? cfg inputIds
  m.language_model.generateFromEmbedsStreamWithPerLayerInputs
    cfg.text_config
    inputIds
    inputsEmbeds
    perLayerInputs
    onStep
    maxNewTokens
    strategy
    eosTokenIds
    prefillMasks

end Gemma4ForConditionalGeneration

end Tyr.Gemma4
