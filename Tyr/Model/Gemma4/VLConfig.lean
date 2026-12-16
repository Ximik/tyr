/-
  Tyr/Model/Gemma4/VLConfig.lean

  Multimodal (vision + text) configuration for Gemma 4.
-/
import Tyr.Model.Gemma4.Config

namespace Tyr.Gemma4

/-- Vision backbone config published in Gemma 4 `config.json`. -/
structure Gemma4VisionConfig where
  hidden_size : Nat := 768
  intermediate_size : Nat := 3072
  num_hidden_layers : Nat := 16
  num_attention_heads : PosNat := 12
  num_key_value_heads : Nat := 12
  /-- A quarter of the head dimension: 2-D RoPE rotates each head's two axis halves in
      channel pairs, so heads have `4 * quarter_head_dim` channels. -/
  quarter_head_dim : PosNat := 16
  patch_size : PosNat := 16
  pooling_kernel_size : PosNat := 3
  position_embedding_size : Nat := 10240
  rms_norm_eps : Float := 1e-6
  rope_theta : Float := 100.0
  standardize : Bool := false
  use_clipped_linears : Bool := false
  /-- The `hidden_size` projections split into query and key/value heads; checked when the config is built. -/
  queryHeadsSplit : num_attention_heads.val * (4 * quarter_head_dim.val) = hidden_size := by decide
  keyValueHeadsSplit : num_key_value_heads * (4 * quarter_head_dim.val) = hidden_size := by decide
  /-- Query heads are whole multiples of K/V heads; checked when the config is built. -/
  kvHeadsDivide : num_key_value_heads ∣ num_attention_heads.val := by decide
  /-- RoPE frequencies and RMSNorm divide by these; checked when the config is built. -/
  floatsPos : 0 < rms_norm_eps ∧ 0 < rope_theta := by native_decide
  deriving Repr


namespace Gemma4VisionConfig

/-- Channels per attention head. -/
def head_dim (cfg : Gemma4VisionConfig) : Nat := 4 * cfg.quarter_head_dim

@[simp] def in_channels (_cfg : Gemma4VisionConfig) : Nat := 3

@[simp] def patchDim (cfg : Gemma4VisionConfig) : Nat :=
  in_channels cfg * cfg.patch_size * cfg.patch_size

end Gemma4VisionConfig

/-- Image processor config published in Gemma 4 `processor_config.json`. -/
structure Gemma4ImageProcessorConfig where
  do_resize : Bool := true
  do_rescale : Bool := true
  do_normalize : Bool := false
  image_mean : Array Float := #[0.0, 0.0, 0.0]
  image_std : Array Float := #[1.0, 1.0, 1.0]
  image_seq_length : Option PosNat := some 280
  max_soft_tokens : Option PosNat := some 280
  patch_size : Nat := 16
  pooling_kernel_size : Nat := 3
  rescale_factor : Float := 1.0 / 255.0
  deriving Repr

namespace Gemma4ImageProcessorConfig

/-- The processor's soft token budget per image: `max_soft_tokens`, else
`image_seq_length`, else none. -/
def softTokenCount (cfg : Gemma4ImageProcessorConfig) : Option PosNat :=
  cfg.max_soft_tokens <|> cfg.image_seq_length

end Gemma4ImageProcessorConfig

/-- Composite Gemma 4 multimodal config. -/
structure Gemma4VLConfig where
  text_config : Config := Config.gemma4_E4B
  vision_config : Gemma4VisionConfig := {}
  image_processor : Gemma4ImageProcessorConfig := {}
  boi_token_id : UInt32 := 255999
  image_token_id : UInt32 := 258880
  eoi_token_id : UInt32 := 258882
  video_token_id : UInt32 := 258884
  audio_token_id : UInt32 := 258881
  vision_soft_tokens_per_image : PosNat := 280
  tie_word_embeddings : Bool := true
  /-- Media placeholder and boundary ids are text tokens; checked when the config is built. -/
  tokenIdsInVocab :
    boi_token_id.toNat < text_config.vocab_size ∧ image_token_id.toNat < text_config.vocab_size ∧
    eoi_token_id.toNat < text_config.vocab_size ∧ video_token_id.toNat < text_config.vocab_size ∧
    audio_token_id.toNat < text_config.vocab_size := by decide
  /-- Image placeholders are replaced by the pad token before text embedding; checked when the
      config is built. -/
  padPresent : text_config.pad_token_id.isSome = true := by decide
  /-- The processor patches and pools like the vision tower; checked when the config is built. -/
  processorMatchesVision : image_processor.patch_size = vision_config.patch_size.val ∧
    image_processor.pooling_kernel_size = vision_config.pooling_kernel_size.val := by decide
  deriving Repr

namespace Gemma4VLConfig

/-- Soft tokens per image: the processor's budget, else the model's. -/
def imageSoftTokenCount (cfg : Gemma4VLConfig) : PosNat :=
  cfg.image_processor.softTokenCount.getD cfg.vision_soft_tokens_per_image

end Gemma4VLConfig

abbrev VisionConfig := Gemma4VisionConfig
abbrev ImageProcessorConfig := Gemma4ImageProcessorConfig
abbrev VLConfig := Gemma4VLConfig

namespace VisionConfig

@[simp] def patchDim (cfg : VisionConfig) : Nat := Gemma4VisionConfig.patchDim cfg

end VisionConfig

namespace ImageProcessorConfig

def softTokenCount (cfg : ImageProcessorConfig) : Option PosNat := Gemma4ImageProcessorConfig.softTokenCount cfg

end ImageProcessorConfig

namespace VLConfig

def imageSoftTokenCount (cfg : VLConfig) : PosNat := Gemma4VLConfig.imageSoftTokenCount cfg

end VLConfig

end Tyr.Gemma4
