/-
  Tyr/Model/Qwen35/Config.lean

  Configuration for the standalone Qwen3.5 text causal-LM implementation.
  Includes dense and MoE variants plus hybrid layer scheduling.
-/
import Tyr.Core.FFI.Basic
import Tyr.Core.TensorStruct
import Tyr.Lib.Tokenizer.Types

namespace Tyr.Qwen35

/-- Per-layer token-mixer kind used by Qwen3.5 hybrid blocks. -/
inductive LayerType where
  | linearAttention
  | fullAttention
  deriving Repr, BEq

namespace LayerType

/-- Parse a HuggingFace `layer_types` string entry. -/
def ofString? (s : String) : Option LayerType :=
  if s == "linear_attention" then
    some .linearAttention
  else if s == "full_attention" then
    some .fullAttention
  else
    none

end LayerType

instance : TensorStruct LayerType where
  map _ x := x
  mapM _ x := pure x
  fold _ init _ := init
  mapAtM _ _ _ x := pure x
  foldAt _ _ _ init _ := init

/-- Hybrid schedule: every `interval`th layer is full attention, the rest linear attention. -/
def defaultLayerTypes (numLayers interval : Nat) : Array LayerType :=
  Array.ofFn (n := numLayers) fun i =>
    if (i.val + 1) % interval == 0 then .fullAttention else .linearAttention

@[simp] theorem defaultLayerTypes_size (numLayers interval : Nat) :
    (defaultLayerTypes numLayers interval).size = numLayers := by
  simp [defaultLayerTypes]

/-- Qwen3.5 text model configuration.
    Dense checkpoints use `num_experts = 0`.
    MoE checkpoints set `num_experts > 0`. -/
structure Qwen35Config where
  vocab_size : PosNat := 248320
  hidden_size : Nat := 4096
  intermediate_size : Nat := 12288
  num_hidden_layers : Nat := 32
  num_attention_heads : PosNat := 16
  num_key_value_heads : PosNat := 4
  head_dim : Nat := 256

  rope_theta : Float := 1000000.0
  /-- Half the leading channels of each head that RoPE rotates (`head_dim * partial_rotary_factor / 2`). -/
  half_rotary_dim : PosNat := 32
  /-- Rotary frequency pair `j` of an image token uses its height position when
      `j % 3 = 1` and `j < 3 * mrope_section[1]`, its width position when `j % 3 = 2`
      and `j < 3 * mrope_section[2]`, else its temporal position. -/
  mrope_section : Vector Nat 3 := #v[11, 11, 10]
  rms_norm_eps : Float := 1e-6

  linear_conv_kernel_dim : PosNat := 4
  linear_key_head_dim : PosNat := 128
  linear_value_head_dim : Nat := 128
  linear_num_key_heads : PosNat := 16
  linear_num_value_heads : Nat := 32

  layer_types : Array LayerType := defaultLayerTypes num_hidden_layers 4

  moe_intermediate_size : Nat := 512
  shared_expert_intermediate_size : Nat := 512
  num_experts_per_tok : Nat := 8
  num_experts : Nat := 0

  tie_word_embeddings : Bool := false
  eos_token_id : Option UInt32 := none
  /-- Linear-attention value heads are a whole multiple of key heads; checked when the config is built. -/
  linearKeyHeadsDivide : linear_num_key_heads.val ∣ linear_num_value_heads := by decide
  /-- Query heads are a whole multiple of K/V heads; checked when the config is built. -/
  kvHeadsDivide : num_key_value_heads.val ∣ num_attention_heads.val := by decide
  /-- RoPE rotates an even prefix of each head; checked when the config is built. -/
  rotaryValid : 2 * half_rotary_dim.val ≤ head_dim := by decide
  /-- One mixer kind per decoder layer; checked when the config is built. -/
  layerTypesSize : layer_types.size = num_hidden_layers := by simp
  /-- MoE routes each token to between one and `num_experts` experts; checked when the config is built. -/
  expertsValid : 0 < num_experts → 0 < num_experts_per_tok ∧ num_experts_per_tok ≤ num_experts := by decide
  /-- Routed experts have a hidden layer; checked when the config is built. -/
  moeWidthPos : 0 < num_experts → 0 < moe_intermediate_size := by decide
  /-- RoPE frequencies and RMSNorm divide by these; checked when the config is built. -/
  ropeThetaPos : 0 < rope_theta := by native_decide
  rmsNormEpsPos : 0 < rms_norm_eps := by native_decide
  /-- Generation stops on and embeds the eos token; checked when the config is built. -/
  eosInVocab : eos_token_id.all (·.toNat < vocab_size.val) = true := by decide
  deriving Repr


namespace Qwen35Config

/-- Default dense Qwen3.5-9B style config. -/
def qwen35_9B : Qwen35Config :=
  { num_experts := 0 }

/-- Default MoE Qwen3.5-35B-A3B style config. -/
def qwen35_35B_A3B : Qwen35Config := {
  vocab_size := 248320
  hidden_size := 2048
  intermediate_size := 0
  num_hidden_layers := 40
  num_attention_heads := 16
  num_key_value_heads := 2
  head_dim := 256
  rope_theta := 1000000.0
  half_rotary_dim := 32
  rms_norm_eps := 1e-6
  linear_conv_kernel_dim := 4
  linear_key_head_dim := 128
  linear_value_head_dim := 128
  linear_num_key_heads := 16
  linear_num_value_heads := 32
  moe_intermediate_size := 512
  shared_expert_intermediate_size := 512
  num_experts_per_tok := 8
  num_experts := 256
  tie_word_embeddings := false
  eos_token_id := none
}

/-- Default multimodal Qwen3.6-35B-A3B text config from Hugging Face `config.json`. -/
def qwen36_35B_A3B : Qwen35Config := {
  vocab_size := 248320
  hidden_size := 2048
  intermediate_size := 0
  num_hidden_layers := 40
  num_attention_heads := 16
  num_key_value_heads := 2
  head_dim := 256
  rope_theta := 10000000.0
  half_rotary_dim := 32
  rms_norm_eps := 1e-6
  linear_conv_kernel_dim := 4
  linear_key_head_dim := 128
  linear_value_head_dim := 128
  linear_num_key_heads := 16
  linear_num_value_heads := 32
  moe_intermediate_size := 512
  shared_expert_intermediate_size := 512
  num_experts_per_tok := 8
  num_experts := 256
  tie_word_embeddings := false
  eos_token_id := some 248044
}

/-- Default dense Qwen3.5-0.8B style config. -/
def qwen35_0_8B : Qwen35Config := {
  vocab_size := 248320
  hidden_size := 1024
  intermediate_size := 3584
  num_hidden_layers := 24
  num_attention_heads := 8
  num_key_value_heads := 2
  head_dim := 256
  rope_theta := 10000000.0
  half_rotary_dim := 32
  rms_norm_eps := 1e-6
  linear_conv_kernel_dim := 4
  linear_key_head_dim := 128
  linear_value_head_dim := 128
  linear_num_key_heads := 16
  linear_num_value_heads := 16
  num_experts := 0
  tie_word_embeddings := true
  eos_token_id := some 248044
}

/-- Linear-attention key projection dimension. -/
@[simp] def linearKeyDim (cfg : Qwen35Config) : Nat :=
  cfg.linear_num_key_heads * cfg.linear_key_head_dim

/-- Linear-attention value projection dimension. -/
@[simp] def linearValueDim (cfg : Qwen35Config) : Nat :=
  cfg.linear_num_value_heads * cfg.linear_value_head_dim

/-- Depthwise-conv channel count for linear-attention fused QKV path. -/
@[simp] def linearConvDim (cfg : Qwen35Config) : Nat :=
  (linearKeyDim cfg) * 2 + (linearValueDim cfg)

theorem linearConvDim_pos (cfg : Qwen35Config) : 0 < linearConvDim cfg := by
  have := Nat.mul_pos cfg.linear_num_key_heads.property cfg.linear_key_head_dim.property
  simp only [linearConvDim, linearKeyDim]; omega

instance (cfg : Qwen35Config) : NeZero cfg.linearConvDim := ⟨Nat.pos_iff_ne_zero.mp cfg.linearConvDim_pos⟩

/-- Repeat factor to broadcast linear K/Q heads to V heads. -/
def linearKVRepeat (cfg : Qwen35Config) : Nat :=
  cfg.linear_num_value_heads / cfg.linear_num_key_heads.val

theorem linear_key_heads_mul_repeat (cfg : Qwen35Config) :
    cfg.linear_num_key_heads.val * linearKVRepeat cfg = cfg.linear_num_value_heads :=
  Nat.mul_div_cancel' cfg.linearKeyHeadsDivide

/-- Whether this config uses MoE FFN blocks. -/
def isMoE (cfg : Qwen35Config) : Bool :=
  cfg.num_experts > 0

/-- Rotary dimension for partial RoPE. -/
def rotaryDim (cfg : Qwen35Config) : Nat :=
  2 * cfg.half_rotary_dim.val

/-- Number of rotary frequencies. -/
def rotaryHalfDim (cfg : Qwen35Config) : Nat :=
  cfg.half_rotary_dim.val

end Qwen35Config

abbrev Config := Qwen35Config

namespace Config

def qwen35_0_8B : Config := Qwen35Config.qwen35_0_8B

def qwen35_9B : Config := Qwen35Config.qwen35_9B

def qwen35_35B_A3B : Config := Qwen35Config.qwen35_35B_A3B

def qwen36_35B_A3B : Config := Qwen35Config.qwen36_35B_A3B

def isMoE (cfg : Config) : Bool := Qwen35Config.isMoE cfg

/-- Whether layer `i` uses full attention (otherwise linear attention). -/
def isFullAttentionLayer (cfg : Config) (i : Fin cfg.num_hidden_layers) : Bool :=
  match cfg.layer_types[i.val]'(by rw [cfg.layerTypesSize]; exact i.isLt) with
  | .fullAttention => true
  | .linearAttention => false

def rotaryDim (cfg : Config) : Nat := Qwen35Config.rotaryDim cfg

def rotaryHalfDim (cfg : Config) : Nat := Qwen35Config.rotaryHalfDim cfg

theorem rotaryDim_le (cfg : Config) : 2 * cfg.rotaryHalfDim ≤ cfg.head_dim := cfg.rotaryValid

@[simp] def linearKeyDim (cfg : Config) : Nat := Qwen35Config.linearKeyDim cfg

@[simp] def linearValueDim (cfg : Config) : Nat := Qwen35Config.linearValueDim cfg

@[simp] def linearConvDim (cfg : Config) : Nat := Qwen35Config.linearConvDim cfg

instance (cfg : Config) : NeZero (Config.linearConvDim cfg) :=
  ⟨Nat.pos_iff_ne_zero.mp (Qwen35Config.linearConvDim_pos cfg)⟩

def linearKVRepeat (cfg : Config) : Nat := Qwen35Config.linearKVRepeat cfg

theorem linear_key_heads_mul_repeat (cfg : Config) :
    cfg.linear_num_key_heads * linearKVRepeat cfg = cfg.linear_num_value_heads :=
  Qwen35Config.linear_key_heads_mul_repeat cfg

end Config

end Tyr.Qwen35
