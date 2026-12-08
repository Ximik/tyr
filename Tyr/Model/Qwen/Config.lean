/-
  Tyr/Model/Qwen/Config.lean

  Configuration for Qwen3 model architecture.
  Qwen3-4B is used as the text encoder for FLUX.2 Klein.
-/
import Tyr.Core.FFI.Basic

namespace Tyr.Qwen

/-- Multimodal RoPE layout from `rope_scaling`: how many rotary frequency
pairs take their position from the temporal, height and width axes, and whether
the axes alternate pair by pair. -/
structure MRopeLayout where
  sections : Array Nat
  interleaved : Bool
  deriving Repr, BEq

/-- Qwen3 model configuration.
    Default values are for Qwen3-4B. -/
structure QwenConfig where
  /-- Vocabulary size -/
  vocab_size : PosNat := 151936
  /-- Hidden dimension -/
  hidden_size : Nat := 2560
  /-- Intermediate (FFN) dimension -/
  intermediate_size : Nat := 6912
  /-- Number of transformer layers -/
  num_hidden_layers : Nat := 28
  /-- Number of attention heads -/
  num_attention_heads : PosNat := 20
  /-- Number of key-value heads (for GQA) -/
  num_key_value_heads : PosNat := 4
  /-- Half the head dimension; each head has `2 * half_head_dim` channels. -/
  half_head_dim : PosNat := 64
  /-- RoPE theta base -/
  rope_theta : Float := 10000.0
  /-- RMSNorm epsilon -/
  rms_norm_eps : Float := 1e-6
  /-- Declared multimodal RoPE layout. The decoder computes plain RoPE over one
  position per token, which every layout equals when a token's three positions
  are equal. -/
  mrope : Option MRopeLayout := none
  /-- Query heads form whole groups over the K/V heads; checked when the config is built. -/
  kvHeadsDivide : num_key_value_heads.val ∣ num_attention_heads.val := by decide
  /-- RoPE frequencies and RMSNorm divide by these; checked when the config is built. -/
  ropeThetaPos : 0 < rope_theta := by native_decide
  rmsNormEpsPos : 0 < rms_norm_eps := by native_decide
  deriving Repr

namespace QwenConfig

/-- Channels per attention head. -/
def head_dim (cfg : QwenConfig) : Nat := 2 * cfg.half_head_dim

/-- Default Qwen3-4B configuration -/
def qwen3_4B : QwenConfig := {}

end QwenConfig

end Tyr.Qwen
