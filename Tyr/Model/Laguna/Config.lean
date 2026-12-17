/-
  Tyr/Model/Laguna/Config.lean

  Configuration for the poolside Laguna text causal-LM implementation
  (Laguna-S-2.1: 118B-A8B MoE, interleaved full/sliding-window attention,
  per-head softplus attention output gating, sigmoid token-choice router).
-/
import Tyr.Core.TensorStruct.Derive
import Tyr.Core.FFI.Basic
import Tyr.Lib.Tokenizer.Types
import Tyr.Core.TensorStruct

namespace Tyr.Laguna

/-- Per-layer attention kind used by Laguna hybrid blocks. -/
inductive LayerType where
  | fullAttention
  | slidingAttention
  deriving Repr, BEq, TensorStruct

namespace LayerType

/-- Parse a HuggingFace `layer_types` string entry. -/
def ofString? (s : String) : Option LayerType :=
  if s == "full_attention" then
    some .fullAttention
  else if s == "sliding_attention" then
    some .slidingAttention
  else
    none

/-- Serialize to HuggingFace-style string. -/
def toString : LayerType → String
  | .fullAttention => "full_attention"
  | .slidingAttention => "sliding_attention"

end LayerType

/-- Default layer schedule: full attention at layers 0, 4, 8, ... (i % 4 == 0),
    sliding-window attention elsewhere. -/
def defaultLayerTypes (numLayers : Nat) : Array LayerType :=
  Array.ofFn (n := numLayers) fun i => if i.val % 4 == 0 then .fullAttention else .slidingAttention

@[simp] theorem defaultLayerTypes_size (numLayers : Nat) : (defaultLayerTypes numLayers).size = numLayers := by
  simp [defaultLayerTypes]

/-- Laguna model configuration.
    Defaults match `poolside/Laguna-S-2.1-NVFP4` (118B-A8B). -/
structure LagunaConfig where
  vocab_size : PosNat := 100352
  hidden_size : Nat := 3072
  intermediate_size : Nat := 12288
  num_hidden_layers : Nat := 48
  /-- Query heads on full-attention layers. -/
  num_attention_heads : PosNat := 48
  /-- Query heads on sliding-window layers. -/
  num_attention_heads_sliding : PosNat := 72
  num_key_value_heads : PosNat := 8
  head_dim : Nat := 128

  rms_norm_eps : Float := 1e-6
  sliding_window : PosNat := 512

  /-- RoPE base for sliding-window layers (plain rope). -/
  rope_theta_sliding : Float := 10000.0
  /-- Half the leading head channels RoPE rotates on sliding-window layers
      (`head_dim * partial_rotary_factor / 2`). -/
  half_rotary_dim_sliding : PosNat := 64
  /-- RoPE base for full-attention layers (YaRN, partial rotary). -/
  rope_theta_full : Float := 500000.0
  /-- Half the leading head channels RoPE rotates on full-attention layers. -/
  half_rotary_dim_full : PosNat := 32
  yarn_factor : Float := 32.0
  yarn_original_max_position_embeddings : PosNat := 8192
  yarn_beta_fast : Float := 32.0
  yarn_beta_slow : Float := 1.0
  yarn_attention_factor : Float := 1.3465735902799727

  num_experts : Nat := 256
  num_experts_per_tok : Nat := 10
  moe_intermediate_size : Nat := 1024
  shared_expert_intermediate_size : Nat := 1024
  norm_topk_prob : Bool := true
  moe_routed_scaling_factor : Float := 2.5
  moe_router_logit_softcapping : Float := 0.0

  /-- Layers that use a dense MLP instead of the MoE block. -/
  mlp_only_layers : Array Nat := #[0]
  layer_types : Array LayerType := defaultLayerTypes num_hidden_layers
  /-- Layers whose routed experts are stored NVFP4-packed; the others store them in `dtype`. -/
  routed_experts_packed : Vector Bool num_hidden_layers := Vector.replicate num_hidden_layers false
  /-- Whether packed experts go through the fused kernel where it applies;
  `false` dequantizes the routed experts on every call. Not a field of the
  checkpoint's config. -/
  fusedMoe : Bool := true
  /-- Whether the fused kernel for packed experts may take the device's native
  NVFP4 path; `false` keeps it on the portable kernels. Not a field of the
  checkpoint's config. -/
  nativePrefill : Bool := true

  eos_token_ids : Array UInt32 := #[2, 24]

  /-- Query heads are whole multiples of K/V heads on both layer kinds; checked when the config is built. -/
  kvHeadsDivideFull : num_key_value_heads.val ∣ num_attention_heads.val := by decide
  kvHeadsDivideSliding : num_key_value_heads.val ∣ num_attention_heads_sliding.val := by decide
  /-- Both layer kinds rotate a prefix of each head; checked when the config is built. -/
  rotaryValid : 2 * half_rotary_dim_full.val ≤ head_dim ∧ 2 * half_rotary_dim_sliding.val ≤ head_dim := by decide
  /-- One attention kind per layer; checked when the config is built. -/
  layerTypesSize : layer_types.size = num_hidden_layers := by simp
  /-- Dense-MLP layer indices name decoder layers; checked when the config is built. -/
  mlpOnlyLayersValid : ∀ i ∈ mlp_only_layers, i < num_hidden_layers := by decide
  /-- MoE routes each token to between one and `num_experts` experts; checked when the config is built. -/
  expertsValid : 0 < num_experts → 0 < num_experts_per_tok ∧ num_experts_per_tok ≤ num_experts := by decide
  /-- Routed experts have a hidden layer; checked when the config is built. -/
  moeWidthPos : 0 < num_experts → 0 < moe_intermediate_size := by decide
  /-- The fused NVFP4 kernel works in blocks of 32 along both projection dimensions, and
      dequantization in groups of 16; checked when the config is built. -/
  packedDims : routed_experts_packed.any id = true → 32 ∣ hidden_size ∧ 32 ∣ moe_intermediate_size := by
    first | exact fun _ => ⟨by decide, by decide⟩ | (intro h; simp at h)
  /-- RoPE frequencies, YaRN and RMSNorm divide by or take logs of these; checked when the
      config is built. -/
  floatsPos : 0 < rms_norm_eps ∧ 0 < rope_theta_sliding ∧ 0 < rope_theta_full ∧ 0 < yarn_factor := by native_decide
  /-- Generation pads finished rows with, and embeds, eos ids; checked when the config is built. -/
  eosInVocab : eos_token_ids.all (·.toNat < vocab_size.val) = true := by native_decide
  deriving Repr

namespace LagunaConfig

/-- Laguna-S-2.1 default config (NVFP4 checkpoint values). -/
def laguna_s_2_1 : LagunaConfig := {}

/-- Attention kind of layer `i`. -/
def layerType (cfg : LagunaConfig) (i : Fin cfg.num_hidden_layers) : LayerType :=
  cfg.layer_types[i.val]'(by rw [cfg.layerTypesSize]; exact i.isLt)

/-- Whether layer `i` uses the dense MLP (`mlp_only_layers`) instead of MoE. -/
def isDenseMlpLayer (cfg : LagunaConfig) (i : Nat) : Bool :=
  cfg.mlp_only_layers.any (· == i)

/-- Whether this config uses MoE FFN blocks at all. -/
def isMoE (cfg : LagunaConfig) : Bool :=
  cfg.num_experts > 0

/-- Rotary dims on full-attention layers (64 for partial_rotary 0.5, head_dim 128). -/
def rotaryDimFull (cfg : LagunaConfig) : Nat :=
  2 * cfg.half_rotary_dim_full

/-- Rotary dims on sliding-window layers (128 for partial_rotary 1.0). -/
def rotaryDimSliding (cfg : LagunaConfig) : Nat :=
  2 * cfg.half_rotary_dim_sliding

end LagunaConfig

abbrev Config := LagunaConfig

namespace Config

def laguna_s_2_1 : Config := LagunaConfig.laguna_s_2_1

def layerType (cfg : Config) (i : Fin cfg.num_hidden_layers) : LayerType := LagunaConfig.layerType cfg i

def isDenseMlpLayer (cfg : Config) (i : Nat) : Bool := LagunaConfig.isDenseMlpLayer cfg i

def isMoE (cfg : Config) : Bool := LagunaConfig.isMoE cfg

def rotaryDimFull (cfg : Config) : Nat := LagunaConfig.rotaryDimFull cfg

def rotaryDimSliding (cfg : Config) : Nat := LagunaConfig.rotaryDimSliding cfg

theorem rotaryDimFull_le (cfg : Config) : 2 * cfg.half_rotary_dim_full ≤ cfg.head_dim := cfg.rotaryValid.1

theorem rotaryDimSliding_le (cfg : Config) : 2 * cfg.half_rotary_dim_sliding ≤ cfg.head_dim := cfg.rotaryValid.2

/-- Whether layer `i` uses full attention (otherwise sliding-window attention). -/
def isFullAttentionLayer (cfg : Config) (i : Fin cfg.num_hidden_layers) : Bool :=
  match cfg.layerType i with
  | .fullAttention => true
  | .slidingAttention => false

/-- Whether layer `i` has a sparse MoE block (otherwise a dense MLP). -/
def isMoELayer (cfg : Config) (i : Nat) : Bool :=
  cfg.isMoE && !cfg.isDenseMlpLayer i

/-- Whether layer `i`'s routed experts are NVFP4-packed. -/
def routedPacked (cfg : Config) (i : Fin cfg.num_hidden_layers) : Bool :=
  cfg.routed_experts_packed[i]

theorem packedDims_of_routed {cfg : Config} {i : Fin cfg.num_hidden_layers} (h : cfg.routedPacked i = true) :
    32 ∣ cfg.hidden_size ∧ 32 ∣ cfg.moe_intermediate_size := by
  apply cfg.packedDims
  simp only [Vector.any_eq_true]
  exact ⟨i.val, i.isLt, by simpa [routedPacked] using h⟩

end Config

end Tyr.Laguna
