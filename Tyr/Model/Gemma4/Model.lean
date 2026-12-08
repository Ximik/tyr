/-
  Tyr/Model/Gemma4/Model.lean

  Standalone Gemma 4 text causal-LM for Tyr.
  Supports:
  - Sliding + full attention hybrid schedule
  - Small-model KV sharing (E2B/E4B)
  - Per-layer input embeddings/projections (E2B/E4B)
  - Dense and MoE feed-forward variants
-/
import Tyr.Model.Gemma4.TypedOps
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.Core
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Attention
import Tyr.Lib.Experts
import Tyr.Core.TensorStruct.Indexed
import Tyr.Model.Gemma4.Config
import Tyr.Lib.Inference.Generation
import Tyr.Core.Typed.Indices

namespace Tyr.Gemma4

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]
variable [DType.ConstantSupported dtype device]

open Tyr
open Tyr.Inference

/-- Gemma 4 RMSNorm with standard learned scale. -/
structure Gemma4RMSNorm (dim : Nat) where
  weight : SomeDTypeTensor #[dim] device
  eps : Float := 1e-6
  deriving TensorStruct

namespace Gemma4RMSNorm

def fromCheckpointWeight {dim : Nat}
    (weight : SomeDTypeTensor #[dim] device)
    (eps : Float := 1e-6)
    : Gemma4RMSNorm (device := device) dim :=
  { weight := weight, eps }

def forward2d {n dim : Nat}
    (m : Gemma4RMSNorm (device := device) dim)
    (x : Tensor { device := device, shape := #[n, dim], dtype := dtype })
    : Tensor { device := device, shape := #[n, dim], dtype := dtype } :=
  let xf : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.toFloat32 x
  let var : Tensor { device := device, shape := #[n, 1], dtype := .Float32 } := Tensor.meanDim (Tensor.mul xf xf) 1 true
  let inv : Tensor { device := device, shape := #[n, 1], dtype := .Float32 } := Tensor.rsqrt (Tensor.addScalar var m.eps)
  let inv : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.broadcastTo inv #[n, dim]
  let scale : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.broadcastTo (Tensor.reshape (Tensor.toFloat32 m.weight.2) #[1, dim]) #[n, dim]
  Tensor.castLike x (Tensor.mul (Tensor.mul xf inv) scale)

def forward3d {batch seq dim : Nat}
    (m : Gemma4RMSNorm (device := device) dim)
    (x : Tensor { device := device, shape := #[batch, seq, dim], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, dim], dtype := dtype } :=
  let flat : Tensor { device := device, shape := #[batch * seq, dim], dtype := dtype } := Tensor.reshape x #[batch * seq, dim]
  Tensor.reshape (forward2d m flat) #[batch, seq, dim]

def forward4d {a b c dim : Nat}
    (m : Gemma4RMSNorm (device := device) dim)
    (x : Tensor { device := device, shape := #[a, b, c, dim], dtype := dtype })
    : Tensor { device := device, shape := #[a, b, c, dim], dtype := dtype } :=
  let flat : Tensor { device := device, shape := #[a * b * c, dim], dtype := dtype } := Tensor.reshape x #[a * b * c, dim]
  Tensor.reshape (forward2d m flat) #[a, b, c, dim]

end Gemma4RMSNorm

/-- Final logits, softcapped as `cap * tanh (logits / cap)` when the config sets a cap. -/
private def capLogits {σ : StaticSpec} [DType.RealFloating σ.dtype] (cfg : Config) (logits : Tensor σ) : Tensor σ :=
  match cfg.final_logit_softcapping with
  | some cap => softcap logits cap
  | none => logits

def rmsNormNoScale2d {n dim : Nat}
    (x : Tensor { device := device, shape := #[n, dim], dtype := dtype })
    (eps : Float := 1e-6)
    : Tensor { device := device, shape := #[n, dim], dtype := dtype } :=
  let xf : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.toFloat32 x
  let var : Tensor { device := device, shape := #[n, 1], dtype := .Float32 } := Tensor.meanDim (Tensor.mul xf xf) 1 true
  let inv : Tensor { device := device, shape := #[n, 1], dtype := .Float32 } := Tensor.rsqrt (Tensor.addScalar var eps)
  let inv : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.broadcastTo inv #[n, dim]
  Tensor.castLike x (Tensor.mul xf inv)

def rmsNormNoScale4d {a b c dim : Nat}
    (x : Tensor { device := device, shape := #[a, b, c, dim], dtype := dtype })
    (eps : Float := 1e-6)
    : Tensor { device := device, shape := #[a, b, c, dim], dtype := dtype } :=
  let flat : Tensor { device := device, shape := #[a * b * c, dim], dtype := dtype } := Tensor.reshape x #[a * b * c, dim]
  Tensor.reshape (rmsNormNoScale2d flat eps) #[a, b, c, dim]

private def rmsNormWeighted4dSlice {a b c dim maxDim : Nat} {weightDType : DType}
    (weight : Tensor { device := device, shape := #[maxDim], dtype := weightDType })
    (x : Tensor { device := device, shape := #[a, b, c, dim], dtype := dtype })
    (eps : Float := 1e-6)
    (hDim : dim ≤ maxDim := by first | exact Config.headDim_le_max _ | exact Config.fullHeadDim_le_max _)
    : Tensor { device := device, shape := #[a, b, c, dim], dtype := dtype } :=
  let w : Tensor { device := device, shape := #[dim], dtype := weightDType } := Tensor.slice weight 0 0 dim
  let xf : Tensor { device := device, shape := #[a * b * c, dim], dtype := dtype } := Tensor.reshape x #[a * b * c, dim]
  let var : Tensor { device := device, shape := #[a * b * c, 1], dtype := dtype } := Tensor.meanDim (Tensor.mul xf xf) 1 true
  let inv : Tensor { device := device, shape := #[a * b * c, 1], dtype := dtype } := Tensor.rsqrt (Tensor.addScalar var eps)
  let inv : Tensor { device := device, shape := #[a * b * c, dim], dtype := dtype } := Tensor.broadcastTo inv #[a * b * c, dim]
  let scale : Tensor { device := device, shape := #[a * b * c, dim], dtype := .Float32 } := Tensor.broadcastTo (Tensor.reshape (Tensor.toFloat32 w) #[1, dim]) #[a * b * c, dim]
  Tensor.castLike x (Tensor.reshape (Tensor.mul (Tensor.toFloat32 (Tensor.mul xf inv)) scale) #[a, b, c, dim])

/-- Dense Gemma 4 MLP.
    Layers whose checkpoint width is smaller than `Config.maxIntermediateSize`
    are zero-padded during load. -/
structure Gemma4MLP (cfg : Config) (dtype : DType := .Float32) where
  gate_proj : Tensor { device := device, shape := #[Config.maxIntermediateSize cfg, cfg.hidden_size], dtype := dtype }
  up_proj : Tensor { device := device, shape := #[Config.maxIntermediateSize cfg, cfg.hidden_size], dtype := dtype }
  down_proj : Tensor { device := device, shape := #[cfg.hidden_size, Config.maxIntermediateSize cfg], dtype := dtype }
  deriving TensorStruct

namespace Gemma4MLP

def forward {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4MLP (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  Tensor.linear3d (Tensor.mul (Tensor.geluTanh (Tensor.linear3d x m.gate_proj)) (Tensor.linear3d x m.up_proj)) m.down_proj

end Gemma4MLP

structure Gemma4TextRouter (cfg : Config) where
  proj : Tensor { device := device, shape := #[cfg.num_experts, cfg.hidden_size], dtype := .Float32 }
  scale : Tensor { device := device, shape := #[cfg.hidden_size], dtype := .Float32 }
  per_expert_scale : Tensor { device := device, shape := #[cfg.num_experts], dtype := .Float32 }
  deriving TensorStruct

namespace Gemma4TextRouter

def forward {tokens : Nat}
    (cfg : Config)
    (m : Gemma4TextRouter (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[tokens, cfg.num_experts], dtype := .Float32 }
      × Tensor { device := device, shape := #[tokens, cfg.top_k_experts], dtype := .Float32 }
      × Indices #[tokens, cfg.top_k_experts] cfg.num_experts device :=
  let normed : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } := rmsNormNoScale2d hidden cfg.rms_norm_eps
  let scaleRoot := 1.0 / Float.sqrt cfg.hidden_size.toFloat
  let scale : Tensor ⟨#[tokens, cfg.hidden_size], dtype, device⟩ :=
    (Tensor.broadcastTo (Tensor.reshape m.scale #[1, cfg.hidden_size]) #[tokens, cfg.hidden_size]).castDType dtype
  let normed : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
    Tensor.mulScalar (Tensor.mul normed scale) scaleRoot
  let probs : Tensor { device := device, shape := #[tokens, cfg.num_experts], dtype := .Float32 } :=
    Tensor.softmax ((Tensor.linear normed (m.proj.castDType dtype)).castDType .Float32)
  let (topValsRaw, topIdx) := Tensor.topKLast2d probs cfg.top_k_experts cfg.topKValid
  let denom : Tensor { device := device, shape := #[tokens, 1], dtype := .Float32 } := Tensor.sumDim topValsRaw 1 true
  let denom : Tensor { device := device, shape := #[tokens, cfg.top_k_experts], dtype := .Float32 } := Tensor.broadcastTo denom #[tokens, cfg.top_k_experts]
  let topVals : Tensor { device := device, shape := #[tokens, cfg.top_k_experts], dtype := .Float32 } := Tensor.div topValsRaw denom
  let scalesFlat : Tensor { device := device, shape := #[tokens * cfg.top_k_experts], dtype := .Float32 } :=
    Tensor.indexSelect m.per_expert_scale (topIdx.reshape #[tokens * cfg.top_k_experts])
  let scales : Tensor { device := device, shape := #[tokens, cfg.top_k_experts], dtype := .Float32 } := Tensor.reshape scalesFlat #[tokens, cfg.top_k_experts]
  (probs, Tensor.mul topVals scales, topIdx)

end Gemma4TextRouter

structure Gemma4TextExperts (cfg : Config) (dtype : DType := .Float32) where
  gate_up_proj : Tensor { device := device, shape := #[cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size], dtype := dtype }
  down_proj : Tensor { device := device, shape := #[cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size], dtype := dtype }
  deriving TensorStruct

namespace Gemma4TextExperts

def forward2d {tokens : Nat} {routingDType : DType} [DType.RealFloating routingDType]
    (cfg : Config) [NeZero cfg.moe_intermediate_size]
    (m : Gemma4TextExperts (dtype := dtype) (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype })
    (topVals : Tensor { device := device, shape := #[tokens, cfg.top_k_experts], dtype := routingDType })
    (topIdx : Indices #[tokens, cfg.top_k_experts] cfg.num_experts device)
    : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
  (Experts.GatedExperts.ofFused m.gate_up_proj m.down_proj).forward .geluTanh hidden topIdx topVals

end Gemma4TextExperts

structure Gemma4MoeBranch (cfg : Config) (dtype : DType := .Float32) where
  router : Gemma4TextRouter (device := device) cfg
  experts : Gemma4TextExperts (dtype := dtype) (device := device) cfg
  post_feedforward_layernorm_1 : Gemma4RMSNorm (device := device) cfg.hidden_size
  post_feedforward_layernorm_2 : Gemma4RMSNorm (device := device) cfg.hidden_size
  pre_feedforward_layernorm_2 : Gemma4RMSNorm (device := device) cfg.hidden_size
  deriving TensorStruct

structure Gemma4PerLayerInputBlock (cfg : Config) (dtype : DType := .Float32) where
  per_layer_input_gate : Tensor { device := device, shape := #[cfg.hidden_size_per_layer_input, cfg.hidden_size], dtype := dtype }
  per_layer_projection : Tensor { device := device, shape := #[cfg.hidden_size, cfg.hidden_size_per_layer_input], dtype := dtype }
  post_per_layer_input_norm : Gemma4RMSNorm (device := device) cfg.hidden_size
  deriving TensorStruct

structure Gemma4Attention (cfg : Config) (dtype : DType := .Float32) where
  q_proj : Tensor { device := device, shape := #[Config.maxAttentionDim cfg, cfg.hidden_size], dtype := dtype }
  k_proj : Tensor { device := device, shape := #[Config.maxKVProjDim cfg, cfg.hidden_size], dtype := dtype }
  v_proj : Tensor { device := device, shape := #[Config.maxKVProjDim cfg, cfg.hidden_size], dtype := dtype }
  o_proj : Tensor { device := device, shape := #[cfg.hidden_size, Config.maxAttentionDim cfg], dtype := dtype }
  q_norm : Gemma4RMSNorm (device := device) (Config.maxHeadDim cfg)
  k_norm : Gemma4RMSNorm (device := device) (Config.maxHeadDim cfg)
  deriving TensorStruct

/-- A sliding layer's keys and values: a ring of `sliding_window` slots. -/
abbrev SlidingKV (cfg : Config) (batch len : Nat) (dtype : DType) :=
  KVCache (device := device) batch cfg.num_key_value_heads cfg.head_dim cfg.sliding_window len dtype

/-- A full layer's keys and values, `cap` positions. -/
abbrev FullKV (cfg : Config) (batch cap len : Nat) (dtype : DType) :=
  KVCache (device := device) batch (Config.fullNumKVHeads cfg) (Config.fullHeadDim cfg) cap len dtype

/-- The keys and values of a layer of the given kind. -/
abbrev KindCache (cfg : Config) (batch cap len : Nat) (dtype : DType) (full : Bool) :=
  Select (SlidingKV (device := device) cfg batch len dtype) (FullKV (device := device) cfg batch cap len dtype) full

/-- The attention of a block over the keys and values of a layer of the given
kind, which the KV-shared layers of that kind reuse. -/
abbrev KindAttend (cfg : Config) (batch n : Nat) (dtype : DType) (full : Bool) :=
  Select (KVCache.Attend (device := device) batch cfg.num_attention_heads cfg.head_dim n dtype)
    (KVCache.Attend (device := device) batch cfg.num_attention_heads (Config.fullHeadDim cfg) n dtype) full

/-- The keys and values of every layer that computes its own, layer `i` of its
kind. -/
abbrev Gemma4Cache (cfg : Config) (batch cap len : Nat) (dtype : DType := .Float32) :=
  IndexedList (fun i => KindCache (device := device) cfg batch cap len dtype (cfg.isFull i)) 0 cfg.ownerLayers

namespace Gemma4Attention

private def qProjSliding {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } :=
  let qW : Tensor { device := device, shape := #[cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size], dtype := dtype } :=
    Tensor.slice m.q_proj 0 0 (cfg.num_attention_heads * cfg.head_dim) (_bounds := by simpa using cfg.qSliding_le)
  Tensor.reshape (Tensor.linear3d x qW) #[batch, seq, cfg.num_attention_heads, cfg.head_dim]

private def qProjFull {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, Config.fullHeadDim cfg], dtype := dtype } :=
  let dim := cfg.num_attention_heads * Config.fullHeadDim cfg
  let qW : Tensor { device := device, shape := #[dim, cfg.hidden_size], dtype := dtype } := Tensor.slice m.q_proj 0 0 dim (_bounds := by simpa [dim] using cfg.qFull_le)
  Tensor.reshape (Tensor.linear3d x qW) #[batch, seq, cfg.num_attention_heads, Config.fullHeadDim cfg]

private def kProjSliding {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
  let rows := cfg.num_key_value_heads * cfg.head_dim
  let kW : Tensor { device := device, shape := #[rows, cfg.hidden_size], dtype := dtype } :=
    Tensor.slice m.k_proj 0 0 rows (_bounds := by simpa [rows] using cfg.kvSliding_le)
  Tensor.reshape (Tensor.linear3d x kW) #[batch, seq, cfg.num_key_value_heads, cfg.head_dim]

private def kProjFull {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, Config.fullNumKVHeads cfg, Config.fullHeadDim cfg], dtype := dtype } :=
  let rows := Config.fullNumKVHeads cfg * Config.fullHeadDim cfg
  let kW : Tensor { device := device, shape := #[rows, cfg.hidden_size], dtype := dtype } :=
    Tensor.slice m.k_proj 0 0 rows (_bounds := by simpa [rows] using cfg.kvFull_le)
  Tensor.reshape (Tensor.linear3d x kW) #[batch, seq, Config.fullNumKVHeads cfg, Config.fullHeadDim cfg]

private def vProjSliding {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
  let rows := cfg.num_key_value_heads * cfg.head_dim
  let vW : Tensor { device := device, shape := #[rows, cfg.hidden_size], dtype := dtype } :=
    Tensor.slice m.v_proj 0 0 rows (_bounds := by simpa [rows] using cfg.kvSliding_le)
  Tensor.reshape (Tensor.linear3d x vW) #[batch, seq, cfg.num_key_value_heads, cfg.head_dim]

private def vProjFull {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, Config.fullNumKVHeads cfg, Config.fullHeadDim cfg], dtype := dtype } :=
  let rows := Config.fullNumKVHeads cfg * Config.fullHeadDim cfg
  let vW : Tensor { device := device, shape := #[rows, cfg.hidden_size], dtype := dtype } :=
    Tensor.slice m.v_proj 0 0 rows (_bounds := by simpa [rows] using cfg.kvFull_le)
  Tensor.reshape (Tensor.linear3d x vW) #[batch, seq, Config.fullNumKVHeads cfg, Config.fullHeadDim cfg]

private def oProjSliding {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * cfg.head_dim], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let cols := cfg.num_attention_heads * cfg.head_dim
  let oW : Tensor { device := device, shape := #[cfg.hidden_size, cols], dtype := dtype } :=
    Tensor.slice m.o_proj 1 0 cols (_bounds := by simpa [cols] using cfg.qSliding_le)
  Tensor.linear3d x oW

private def oProjFull {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * Config.fullHeadDim cfg], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let cols := cfg.num_attention_heads * Config.fullHeadDim cfg
  let oW : Tensor { device := device, shape := #[cfg.hidden_size, cols], dtype := dtype } :=
    Tensor.slice m.o_proj 1 0 cols (_bounds := by simpa [cols] using cfg.qFull_le)
  Tensor.linear3d x oW

private def attentionScale (d : Nat) : Float :=
  Float.sqrt d.toFloat

private def attentionSlidingNoCache {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let q0 := qProjSliding cfg m x
  let k0 := kProjSliding cfg m x
  let v0 := vProjSliding cfg m x
  let q1 := rmsNormWeighted4dSlice m.q_norm.weight.2 q0 m.q_norm.eps
  let k1 := rmsNormWeighted4dSlice m.k_norm.weight.2 k0 m.k_norm.eps
  let q2 : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } := Tensor.applyRotary q1 cos sin
  let k2 : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } := Tensor.applyRotary k1 cos sin
  let v2 : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } := rmsNormNoScale4d v0 cfg.rms_norm_eps
  let qh : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, seq, cfg.head_dim], dtype := dtype } :=
    Tensor.mulScalar (transposeAttention q2) (attentionScale cfg.head_dim)
  let kh : Tensor { device := device, shape := #[batch, cfg.num_key_value_heads, seq, cfg.head_dim], dtype := dtype } := transposeAttention k2
  let vh : Tensor { device := device, shape := #[batch, cfg.num_key_value_heads, seq, cfg.head_dim], dtype := dtype } := transposeAttention v2
  let attn : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, seq, cfg.head_dim], dtype := dtype } :=
    Tensor.attentionWindow qh kh vh cfg.sliding_window (hkv := cfg.slidingKVHeadsDivide)
  let out : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * cfg.head_dim], dtype := dtype } :=
    Tensor.reshape (transposeAttention attn) #[batch, seq, cfg.num_attention_heads * cfg.head_dim]
  oProjSliding cfg m out

private def attentionFullNoCache {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[seq, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let q0 := qProjFull cfg m x
  let kRaw := kProjFull cfg m x
  let vRaw :=
    if cfg.attention_k_eq_v then
      kRaw
    else
      vProjFull cfg m x
  let q1 := rmsNormWeighted4dSlice m.q_norm.weight.2 q0 m.q_norm.eps
  let k1 := rmsNormWeighted4dSlice m.k_norm.weight.2 kRaw m.k_norm.eps
  let q2 : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, Config.fullHeadDim cfg], dtype := dtype } := Tensor.applyRotary q1 cos sin
  let k2 : Tensor { device := device, shape := #[batch, seq, Config.fullNumKVHeads cfg, Config.fullHeadDim cfg], dtype := dtype } := Tensor.applyRotary k1 cos sin
  let v2 : Tensor { device := device, shape := #[batch, seq, Config.fullNumKVHeads cfg, Config.fullHeadDim cfg], dtype := dtype } := rmsNormNoScale4d vRaw cfg.rms_norm_eps
  let qh : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, seq, Config.fullHeadDim cfg], dtype := dtype } :=
    Tensor.mulScalar (transposeAttention q2) (attentionScale (Config.fullHeadDim cfg))
  let kh : Tensor { device := device, shape := #[batch, Config.fullNumKVHeads cfg, seq, Config.fullHeadDim cfg], dtype := dtype } := transposeAttention k2
  let vh : Tensor { device := device, shape := #[batch, Config.fullNumKVHeads cfg, seq, Config.fullHeadDim cfg], dtype := dtype } := transposeAttention v2
  let attn : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, seq, Config.fullHeadDim cfg], dtype := dtype } :=
    Tensor.attentionGQA qh kh vh true (hkv := cfg.fullKVHeadsDivide)
  let out : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * Config.fullHeadDim cfg], dtype := dtype } :=
    Tensor.reshape (transposeAttention attn) #[batch, seq, cfg.num_attention_heads * Config.fullHeadDim cfg]
  oProjFull cfg m out

/-- Scaled queries, keys and values of a sliding layer for a block of `n` positions. -/
private def slidingQKV {batch n : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, n, cfg.head_dim], dtype := dtype } ×
      Tensor { device := device, shape := #[batch, cfg.num_key_value_heads, n, cfg.head_dim], dtype := dtype } ×
      Tensor { device := device, shape := #[batch, cfg.num_key_value_heads, n, cfg.head_dim], dtype := dtype } :=
  let q1 := rmsNormWeighted4dSlice m.q_norm.weight.2 (qProjSliding cfg m x) m.q_norm.eps
  let k1 := rmsNormWeighted4dSlice m.k_norm.weight.2 (kProjSliding cfg m x) m.k_norm.eps
  let q2 : Tensor { device := device, shape := #[batch, n, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } := Tensor.applyRotary q1 cos sin
  let k2 : Tensor { device := device, shape := #[batch, n, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } := Tensor.applyRotary k1 cos sin
  let v2 : Tensor { device := device, shape := #[batch, n, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    rmsNormNoScale4d (vProjSliding cfg m x) cfg.rms_norm_eps
  (Tensor.mulScalar (transposeAttention q2) (attentionScale cfg.head_dim), transposeAttention k2, transposeAttention v2)

/-- Scaled queries of a sliding layer for a block of `n` positions. -/
private def slidingQuery {batch n : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, n, cfg.head_dim], dtype := dtype } :=
  let q1 := rmsNormWeighted4dSlice m.q_norm.weight.2 (qProjSliding cfg m x) m.q_norm.eps
  let q2 : Tensor { device := device, shape := #[batch, n, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } := Tensor.applyRotary q1 cos sin
  Tensor.mulScalar (transposeAttention q2) (attentionScale cfg.head_dim)

private def slidingOutput {batch n : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (attn : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, n, cfg.head_dim], dtype := dtype })
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } :=
  oProjSliding cfg m (Tensor.reshape (transposeAttention attn) #[batch, n, cfg.num_attention_heads * cfg.head_dim])

/-- Scaled queries, keys and values of a full layer for a block of `n` positions. -/
private def fullQKV {batch n : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, n, Config.fullHeadDim cfg], dtype := dtype } ×
      Tensor { device := device, shape := #[batch, Config.fullNumKVHeads cfg, n, Config.fullHeadDim cfg], dtype := dtype } ×
      Tensor { device := device, shape := #[batch, Config.fullNumKVHeads cfg, n, Config.fullHeadDim cfg], dtype := dtype } :=
  let kRaw := kProjFull cfg m x
  let vRaw := if cfg.attention_k_eq_v then kRaw else vProjFull cfg m x
  let q1 := rmsNormWeighted4dSlice m.q_norm.weight.2 (qProjFull cfg m x) m.q_norm.eps
  let k1 := rmsNormWeighted4dSlice m.k_norm.weight.2 kRaw m.k_norm.eps
  let q2 : Tensor { device := device, shape := #[batch, n, cfg.num_attention_heads, Config.fullHeadDim cfg], dtype := dtype } := Tensor.applyRotary q1 cos sin
  let k2 : Tensor { device := device, shape := #[batch, n, Config.fullNumKVHeads cfg, Config.fullHeadDim cfg], dtype := dtype } := Tensor.applyRotary k1 cos sin
  let v2 : Tensor { device := device, shape := #[batch, n, Config.fullNumKVHeads cfg, Config.fullHeadDim cfg], dtype := dtype } := rmsNormNoScale4d vRaw cfg.rms_norm_eps
  (Tensor.mulScalar (transposeAttention q2) (attentionScale (Config.fullHeadDim cfg)), transposeAttention k2, transposeAttention v2)

/-- Scaled queries of a full layer for a block of `n` positions. -/
private def fullQuery {batch n : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, n, Config.fullHeadDim cfg], dtype := dtype } :=
  let q1 := rmsNormWeighted4dSlice m.q_norm.weight.2 (qProjFull cfg m x) m.q_norm.eps
  let q2 : Tensor { device := device, shape := #[batch, n, cfg.num_attention_heads, Config.fullHeadDim cfg], dtype := dtype } := Tensor.applyRotary q1 cos sin
  Tensor.mulScalar (transposeAttention q2) (attentionScale (Config.fullHeadDim cfg))

private def fullOutput {batch n : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (attn : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, n, Config.fullHeadDim cfg], dtype := dtype })
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } :=
  oProjFull cfg m (Tensor.reshape (transposeAttention attn) #[batch, n, cfg.num_attention_heads * Config.fullHeadDim cfg])

/-- Attention of a layer that computes its own keys and values, of kind `full`,
for a block of `n` positions after the `len` in `cache`, which the block extends;
also the block's attention over those keys, for the KV-shared layers of the kind. -/
def forwardOwner {batch n cap len : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (full : Bool)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (slidingCos slidingSin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    (fullCos fullSin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (cache : KindCache (device := device) cfg batch cap len dtype full)
    (fits : len + n ≤ cap) (pad : Option (KVCache.Padding batch) := none)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      KindCache (device := device) cfg batch cap (len + n) dtype full × KindAttend (device := device) cfg batch n dtype full :=
  match full, cache with
  | false, .ofFalse c =>
    let (q, k, v) := slidingQKV cfg m x slidingCos slidingSin
    let (attend, c) := c.attendWindowWith cfg.slidingKVHeadsDivide k v pad
    (slidingOutput cfg m (attend q), .ofFalse c, .ofFalse attend)
  | true, .ofTrue c =>
    let (q, k, v) := fullQKV cfg m x fullCos fullSin
    let (attend, c) := c.attendWith cfg.fullKVHeadsDivide k v fits pad
    (fullOutput cfg m (attend q), .ofTrue c, .ofTrue attend)

/-- `forwardOwner` for a first block whose attention edges each kind's mask gives. -/
def forwardOwnerMasked {batch n cap : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (full : Bool)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (slidingCos slidingSin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    (fullCos fullSin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (slidingMask fullMask : Tensor { device := device, shape := #[batch, n, n], dtype := .Int64 })
    (cache : KindCache (device := device) cfg batch cap 0 dtype full)
    (fits : n ≤ cap)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      KindCache (device := device) cfg batch cap (0 + n) dtype full × KindAttend (device := device) cfg batch n dtype full :=
  match full, cache with
  | false, .ofFalse c =>
    let (q, k, v) := slidingQKV cfg m x slidingCos slidingSin
    let (attend, c) := c.attendWindowMaskedWith cfg.slidingKVHeadsDivide k v slidingMask
    (slidingOutput cfg m (attend q), .ofFalse c, .ofFalse attend)
  | true, .ofTrue c =>
    let (q, k, v) := fullQKV cfg m x fullCos fullSin
    let (attend, c) := c.attendMaskedWith cfg.fullKVHeadsDivide k v fullMask fits
    (fullOutput cfg m (attend q), .ofTrue c, .ofTrue attend)

/-- Attention of a KV-shared layer of kind `full`: its queries through `attend`,
the attention of its source layer for the same block. -/
def forwardShared {batch n : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (full : Bool)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (slidingCos slidingSin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    (fullCos fullSin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (attend : KindAttend (device := device) cfg batch n dtype full)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } :=
  match full, attend with
  | false, .ofFalse attend => slidingOutput cfg m (attend (slidingQuery cfg m x slidingCos slidingSin))
  | true, .ofTrue attend => fullOutput cfg m (attend (fullQuery cfg m x fullCos fullSin))

def forward {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Attention (dtype := dtype) (device := device) cfg)
    (layerType : LayerType)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (slidingCos : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (slidingSin : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (fullCos : Tensor { device := device, shape := #[seq, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (fullSin : Tensor { device := device, shape := #[seq, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  match layerType with
  | .slidingAttention => attentionSlidingNoCache cfg m x slidingCos slidingSin
  | .fullAttention => attentionFullNoCache cfg m x fullCos fullSin

end Gemma4Attention

structure Gemma4Layer (cfg : Config) (dtype : DType := .Float32) where
  layerIdx : Nat
  layerType : LayerType
  self_attn : Gemma4Attention (dtype := dtype) (device := device) cfg
  mlp : Gemma4MLP (dtype := dtype) (device := device) cfg
  input_layernorm : Gemma4RMSNorm (device := device) cfg.hidden_size
  post_attention_layernorm : Gemma4RMSNorm (device := device) cfg.hidden_size
  pre_feedforward_layernorm : Gemma4RMSNorm (device := device) cfg.hidden_size
  post_feedforward_layernorm : Gemma4RMSNorm (device := device) cfg.hidden_size
  per_layer_input : Option (Gemma4PerLayerInputBlock (dtype := dtype) (device := device) cfg) := none
  moe : When (Gemma4MoeBranch (dtype := dtype) (device := device) cfg) (Config.isMoE cfg)
  layer_scalar : Tensor { device := device, shape := #[1], dtype := dtype }
  deriving TensorStruct

namespace Gemma4Layer

private def applyLayerScalar {batch seq : Nat}
    (cfg : Config)
    (scale : Tensor { device := device, shape := #[1], dtype := dtype })
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let s : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } := Tensor.broadcastTo (Tensor.reshape scale #[1, 1, 1]) #[batch, seq, cfg.hidden_size]
  Tensor.mul x s

private def applyPerLayerInput {batch seq : Nat}
    (cfg : Config)
    (block : Gemma4PerLayerInputBlock (dtype := dtype) (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInput : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size_per_layer_input], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let residual := hidden
  let gated : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size_per_layer_input], dtype := dtype } :=
    Tensor.geluTanh (Tensor.linear3d hidden block.per_layer_input_gate)
  let mixed := Tensor.mul gated perLayerInput
  let projected : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } := Tensor.linear3d mixed block.per_layer_projection
  let projected := block.post_per_layer_input_norm.forward3d projected
  Tensor.add residual projected

/-- Everything after attention: the residual, the feed-forward block (dense,
with the routed experts when present), the per-layer input and the layer scale. -/
private def afterAttention {batch seq : Nat}
    (cfg : Config)
    (layer : Gemma4Layer (dtype := dtype) (device := device) cfg)
    (x attn : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInput : Option (Tensor { device := device, shape := #[batch, seq, cfg.hidden_size_per_layer_input], dtype := dtype }))
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let h2 := Tensor.add x (layer.post_attention_layernorm.forward3d attn)
  let h3 := layer.pre_feedforward_layernorm.forward3d h2
  let mlpOut := layer.mlp.forward cfg h3
  let ffCombined :=
    match hMoe : Config.isMoE cfg, layer.moe with
    | true, .ofTrue moe =>
      have : NeZero cfg.moe_intermediate_size :=
        ⟨Nat.pos_iff_ne_zero.mp (cfg.moeValid (by simpa [Config.isMoE, Gemma4Config.isMoE] using hMoe)).2⟩
      let denseBranch := moe.post_feedforward_layernorm_1.forward3d mlpOut
      let tokens := batch * seq
      let routerInput : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } := Tensor.reshape h2 #[tokens, cfg.hidden_size]
      let (_routerProbs, topVals, topIdx) := moe.router.forward cfg routerInput
      let expertInput2d : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
        moe.pre_feedforward_layernorm_2.forward2d routerInput
      let expert2d := moe.experts.forward2d cfg expertInput2d topVals topIdx
      let expert3d : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } := Tensor.reshape expert2d #[batch, seq, cfg.hidden_size]
      Tensor.add denseBranch (moe.post_feedforward_layernorm_2.forward3d expert3d)
    | false, .ofFalse () =>
      mlpOut
  let h4 := Tensor.add h2 (layer.post_feedforward_layernorm.forward3d ffCombined)
  let h5 :=
    match layer.per_layer_input, perLayerInput with
    | some block, some p => applyPerLayerInput cfg block h4 p
    | _, _ => h4
  applyLayerScalar cfg layer.layer_scalar h5

def forward {batch seq : Nat}
    (cfg : Config)
    (layer : Gemma4Layer (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (slidingCos : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (slidingSin : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (fullCos : Tensor { device := device, shape := #[seq, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (fullSin : Tensor { device := device, shape := #[seq, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (perLayerInput : Option (Tensor { device := device, shape := #[batch, seq, cfg.hidden_size_per_layer_input], dtype := dtype }) := none)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let attn := layer.self_attn.forward cfg layer.layerType (layer.input_layernorm.forward3d x) slidingCos slidingSin fullCos fullSin
  afterAttention cfg layer x attn perLayerInput

/-- `forward` of a layer of kind `full` that computes its own keys and values,
for a block of `n` positions after the `len` in `cache`; see
`Gemma4Attention.forwardOwner`. -/
def forwardOwner {batch n cap len : Nat}
    (cfg : Config)
    (layer : Gemma4Layer (dtype := dtype) (device := device) cfg)
    (full : Bool)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (slidingCos slidingSin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    (fullCos fullSin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (cache : KindCache (device := device) cfg batch cap len dtype full)
    (fits : len + n ≤ cap)
    (perLayerInput : Option (Tensor { device := device, shape := #[batch, n, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (pad : Option (KVCache.Padding batch) := none)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      KindCache (device := device) cfg batch cap (len + n) dtype full × KindAttend (device := device) cfg batch n dtype full :=
  let (attn, cache, attend) := layer.self_attn.forwardOwner cfg full (layer.input_layernorm.forward3d x)
    slidingCos slidingSin fullCos fullSin cache fits pad
  (afterAttention cfg layer x attn perLayerInput, cache, attend)

/-- `forwardOwner` for a first block whose attention edges each kind's mask gives. -/
def forwardOwnerMasked {batch n cap : Nat}
    (cfg : Config)
    (layer : Gemma4Layer (dtype := dtype) (device := device) cfg)
    (full : Bool)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (slidingCos slidingSin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    (fullCos fullSin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (slidingMask fullMask : Tensor { device := device, shape := #[batch, n, n], dtype := .Int64 })
    (cache : KindCache (device := device) cfg batch cap 0 dtype full)
    (fits : n ≤ cap)
    (perLayerInput : Option (Tensor { device := device, shape := #[batch, n, cfg.hidden_size_per_layer_input], dtype := dtype }))
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      KindCache (device := device) cfg batch cap (0 + n) dtype full × KindAttend (device := device) cfg batch n dtype full :=
  let (attn, cache, attend) := layer.self_attn.forwardOwnerMasked cfg full (layer.input_layernorm.forward3d x)
    slidingCos slidingSin fullCos fullSin slidingMask fullMask cache fits
  (afterAttention cfg layer x attn perLayerInput, cache, attend)

/-- `forward` of a KV-shared layer of kind `full`, attending through `attend`. -/
def forwardShared {batch n : Nat}
    (cfg : Config)
    (layer : Gemma4Layer (dtype := dtype) (device := device) cfg)
    (full : Bool)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (slidingCos slidingSin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 })
    (fullCos fullSin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (attend : KindAttend (device := device) cfg batch n dtype full)
    (perLayerInput : Option (Tensor { device := device, shape := #[batch, n, cfg.hidden_size_per_layer_input], dtype := dtype }))
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } :=
  let attn := layer.self_attn.forwardShared cfg full (layer.input_layernorm.forward3d x)
    slidingCos slidingSin fullCos fullSin attend
  afterAttention cfg layer x attn perLayerInput

end Gemma4Layer

structure Gemma4Model (cfg : Config) (dtype : DType := .Float32) where
  embed_tokens : Tensor { device := device, shape := #[cfg.vocab_size, cfg.hidden_size], dtype := dtype }
  embed_tokens_per_layer :
    Option (Tensor { device := device, shape := #[cfg.vocab_size_per_layer_input, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input], dtype := dtype }) := none
  per_layer_model_projection :
    Option (Tensor { device := device, shape := #[cfg.num_hidden_layers * cfg.hidden_size_per_layer_input, cfg.hidden_size], dtype := dtype }) := none
  per_layer_projection_norm : Option (Gemma4RMSNorm (device := device) cfg.hidden_size_per_layer_input) := none
  layers : Vector (Gemma4Layer (dtype := dtype) (device := device) cfg) cfg.num_hidden_layers
  norm : Gemma4RMSNorm (device := device) cfg.hidden_size
  deriving TensorStruct

namespace Gemma4Model

private def extractPerLayerInput? {batch seq : Nat}
    (cfg : Config)
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (layerIdx : Fin cfg.num_hidden_layers)
    : Option (Tensor { device := device, shape := #[batch, seq, cfg.hidden_size_per_layer_input], dtype := dtype }) :=
  match perLayerInputs with
  | some t =>
    let one : Tensor { device := device, shape := #[batch, seq, 1, cfg.hidden_size_per_layer_input], dtype := dtype } := Tensor.slice t 2 layerIdx 1
    some (Tensor.reshape one #[batch, seq, cfg.hidden_size_per_layer_input])
  | none => none

def embedTokens {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Model (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  Tensor.mulScalar (Tensor.embedding inputIds m.embed_tokens) (Float.sqrt cfg.hidden_size.toFloat)

def computePerLayerInputs {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4Model (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }) :=
  match m.embed_tokens_per_layer, m.per_layer_model_projection, m.per_layer_projection_norm with
  | some tokEmbTable, some projW, some projNorm =>
    let tokEmbFlat : Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input], dtype := dtype } :=
      if h : 0 < cfg.hidden_size_per_layer_input then
        Tensor.mulScalar
          (Tensor.embedding (inputIds.widen (cfg.perLayerVocab h)) tokEmbTable)
          (Float.sqrt cfg.hidden_size_per_layer_input.toFloat)
      else Tensor.castLike inputsEmbeds (Tensor.zeros #[batch, seq, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input] false device)
    let tokEmb : Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype } :=
      Tensor.reshape tokEmbFlat #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input]
    let projScale := 1.0 / Float.sqrt cfg.hidden_size.toFloat
    let projFlat : Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input], dtype := dtype } :=
      Tensor.mulScalar (Tensor.linear3d inputsEmbeds projW) projScale
    let proj4d : Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype } :=
      Tensor.reshape projFlat #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input]
    let proj4d := projNorm.forward4d proj4d
    some (Tensor.mulScalar (Tensor.add proj4d tokEmb) (Float.sqrt 0.5))
  | _, _, _ =>
    none

private def precomputeSlidingRotary {seq : Nat}
    (cfg : Config)
    (device : Device)
    : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 } × Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 } :=
  Tensor.rotaryFreqs seq cfg.half_head_dim cfg.sliding_rope_theta device

private def precomputeFullRotary {seq : Nat}
    (cfg : Config)
    (device : Device)
    : Tensor { device := device, shape := #[seq, Config.fullHalfHeadDim cfg], dtype := .Float32 } × Tensor { device := device, shape := #[seq, Config.fullHalfHeadDim cfg], dtype := .Float32 } :=
  let fullHalf := Config.fullHalfHeadDim cfg
  let rotHalf := Config.fullRotaryHalfDim cfg
  have hRot : rotHalf ≤ fullHalf := cfg.fullRotaryValid
  let (cos0, sin0) := Tensor.rotaryFreqs seq (Config.fullHalfHeadDim cfg) cfg.full_rope_theta device
  let cosRot : Tensor { device := device, shape := #[seq, rotHalf], dtype := .Float32 } := Tensor.slice cos0 1 0 rotHalf
  let sinRot : Tensor { device := device, shape := #[seq, rotHalf], dtype := .Float32 } := Tensor.slice sin0 1 0 rotHalf
  let passHalf : Nat := fullHalf - rotHalf
  let cosPass : Tensor { device := device, shape := #[seq, passHalf], dtype := .Float32 } := onesFloatOn device
  let sinPass : Tensor { device := device, shape := #[seq, passHalf], dtype := .Float32 } := zerosFloatOn device
  ((Tensor.cat cosRot cosPass 1).reshape #[seq, fullHalf] (by simp [passHalf, Nat.add_sub_cancel' hRot]),
   (Tensor.cat sinRot sinPass 1).reshape #[seq, fullHalf] (by simp [passHalf, Nat.add_sub_cancel' hRot]))

/-- Every layer in order on a block: layer `i < ownerLayers` through `owner i`,
which also gives the block's attention over its keys and values; then each
KV-shared layer through `shared i`, given the attention of its source layer. -/
private def runLayers {batch n : Nat} {C C' : Nat → Type} {H : Type} (cfg : Config)
    (caches : IndexedList C 0 cfg.ownerLayers) (hidden : H)
    (owner : (i : Nat) → i < cfg.ownerLayers → H → C i →
      H × C' i × KindAttend (device := device) cfg batch n dtype (cfg.isFull i))
    (shared : (i : Nat) → i < cfg.num_hidden_layers → H →
      KindAttend (device := device) cfg batch n dtype (cfg.isFull i) → H) :
    H × IndexedList C' 0 cfg.ownerLayers :=
  let (hidden, results) := caches.mapAccumIn (fun i hi hidden cache =>
    let (hidden, cache, attend) := owner i (by omega) hidden cache
    (hidden, (cache, attend))) hidden
  let attends := results.map fun _ r => r.2
  (sharedFrom attends cfg.ownerLayers (Nat.le_refl _) hidden, results.map fun _ r => r.1)
where
  sharedFrom (attends : IndexedList (fun i => KindAttend (device := device) cfg batch n dtype (cfg.isFull i)) 0 cfg.ownerLayers)
      (i : Nat) (hi : cfg.ownerLayers ≤ i) (hidden : H) : H :=
    if hlt : i < cfg.num_hidden_layers then
      let ⟨s, hs, hkind⟩ := cfg.sharedSource i hi hlt
      have hkind : cfg.isFull (0 + s) = cfg.isFull i := by rw [Nat.zero_add]; exact hkind
      sharedFrom attends (i + 1) (by omega) (shared i hlt hidden (hkind ▸ attends.get s hs))
    else
      hidden
  termination_by cfg.num_hidden_layers - i

private theorem owner_lt (cfg : Config) {i : Nat} (h : i < cfg.ownerLayers) : i < cfg.num_hidden_layers := by
  simp only [Config.ownerLayers] at h; omega

/-- Empty caches of capacity `cap` for the layers that compute their own keys
and values; Lean may share their storage, so caches written in place come from
`allocCacheIO`. -/
def initCache {batch : Nat} (cfg : Config) (cap : Nat) (cacheDevice : Device)
    [DType.ConstantSupported dtype cacheDevice] (h : 0 < cap := by omega) :
    Gemma4Cache (dtype := dtype) (device := cacheDevice) cfg batch cap 0 :=
  IndexedList.ofFnIn fun i _ => Id.run <| Select.build (cfg.isFull i)
    (pure (KVCache.init (batch := batch) (heads := cfg.num_key_value_heads) (headDim := cfg.head_dim)
      cfg.sliding_window cacheDevice dtype cfg.sliding_window.property))
    (pure (KVCache.init (batch := batch) (heads := Config.fullNumKVHeads cfg) (headDim := Config.fullHeadDim cfg)
      cap cacheDevice dtype h))

/-- Empty caches of capacity `cap`, each layer's with its own storage. -/
def allocCacheIO (cfg : Config) (batch cap : Nat) (cacheDevice : Device)
    [DType.ConstantSupported dtype cacheDevice] (h : 0 < cap) :
    IO (Gemma4Cache (dtype := dtype) (device := cacheDevice) cfg batch cap 0) :=
  IndexedList.ofFnM (fun i => Select.build (cfg.isFull i)
    (KVCache.allocIO batch cfg.num_key_value_heads cfg.head_dim cfg.sliding_window cacheDevice dtype cfg.sliding_window.property)
    (KVCache.allocIO batch (Config.fullNumKVHeads cfg) (Config.fullHeadDim cfg) cap cacheDevice dtype h))
    0 cfg.ownerLayers

/-- The final normalized hidden states of a block of `n` positions after the
`len` in `caches`, which the block extends; `*CosAll`/`*SinAll` are the rotary
rows of every position up to the capacity. -/
def forwardCached {batch n cap len : Nat}
    (cfg : Config)
    (m : Gemma4Model (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, n, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (caches : Gemma4Cache (dtype := dtype) (device := device) cfg batch cap len)
    (fits : len + n ≤ cap)
    (slidingCosAll slidingSinAll : Tensor { device := device, shape := #[cap, cfg.half_head_dim], dtype := .Float32 })
    (fullCosAll fullSinAll : Tensor { device := device, shape := #[cap, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (pad : Option (KVCache.Padding batch) := none)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      Gemma4Cache (dtype := dtype) (device := device) cfg batch cap (len + n) :=
  let slidingCos : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 } := Tensor.slice slidingCosAll 0 len n
  let slidingSin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 } := Tensor.slice slidingSinAll 0 len n
  let fullCos : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 } := Tensor.slice fullCosAll 0 len n
  let fullSin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 } := Tensor.slice fullSinAll 0 len n
  let (hidden, caches) := runLayers cfg caches inputsEmbeds
    (fun i hi hidden cache =>
      Gemma4Layer.forwardOwner cfg (m.layers.get ⟨i, owner_lt cfg hi⟩) (cfg.isFull i) hidden
        slidingCos slidingSin fullCos fullSin cache fits
        (extractPerLayerInput? cfg perLayerInputs ⟨i, owner_lt cfg hi⟩) pad)
    (fun i hi hidden attend =>
      Gemma4Layer.forwardShared cfg (m.layers.get ⟨i, hi⟩) (cfg.isFull i) hidden
        slidingCos slidingSin fullCos fullSin attend (extractPerLayerInput? cfg perLayerInputs ⟨i, hi⟩))
  (m.norm.forward3d hidden, caches)

/-- `forwardCached` for a first block whose attention edges each kind's mask gives. -/
def forwardMaskedPrefill {batch n cap : Nat}
    (cfg : Config)
    (m : Gemma4Model (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, n, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (caches : Gemma4Cache (dtype := dtype) (device := device) cfg batch cap 0)
    (fits : n ≤ cap)
    (slidingCosAll slidingSinAll : Tensor { device := device, shape := #[cap, cfg.half_head_dim], dtype := .Float32 })
    (fullCosAll fullSinAll : Tensor { device := device, shape := #[cap, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (slidingMask fullMask : Tensor { device := device, shape := #[batch, n, n], dtype := .Int64 })
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      Gemma4Cache (dtype := dtype) (device := device) cfg batch cap (0 + n) :=
  let slidingCos : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 } := Tensor.slice slidingCosAll 0 0 n
  let slidingSin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 } := Tensor.slice slidingSinAll 0 0 n
  let fullCos : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 } := Tensor.slice fullCosAll 0 0 n
  let fullSin : Tensor { device := device, shape := #[n, Config.fullHalfHeadDim cfg], dtype := .Float32 } := Tensor.slice fullSinAll 0 0 n
  let (hidden, caches) := runLayers cfg caches inputsEmbeds
    (fun i hi hidden cache =>
      Gemma4Layer.forwardOwnerMasked cfg (m.layers.get ⟨i, owner_lt cfg hi⟩) (cfg.isFull i) hidden
        slidingCos slidingSin fullCos fullSin slidingMask fullMask cache fits
        (extractPerLayerInput? cfg perLayerInputs ⟨i, owner_lt cfg hi⟩))
    (fun i hi hidden attend =>
      Gemma4Layer.forwardShared cfg (m.layers.get ⟨i, hi⟩) (cfg.isFull i) hidden
        slidingCos slidingSin fullCos fullSin attend (extractPerLayerInput? cfg perLayerInputs ⟨i, hi⟩))
  (m.norm.forward3d hidden, caches)

/-- Full-sequence evaluation. With KV-shared layers it runs the cached path on a
temporary cache, so shared layers read the same keys and values as in prefill
and decode; otherwise every layer runs uncached. -/
private def forwardEmbedsCore {batch seq : Nat}
    (cfg : Config) (m : Gemma4Model (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } := Id.run do
  let (slidingCos, slidingSin) := precomputeSlidingRotary (seq := seq) cfg inputsEmbeds.device
  let (fullCos, fullSin) := precomputeFullRotary (seq := seq) cfg inputsEmbeds.device
  if h : cfg.num_kv_shared_layers > 0 ∧ 0 < seq then
    return (forwardCached cfg m inputsEmbeds perLayerInputs (initCache (batch := batch) cfg seq device h.2)
      (by omega) slidingCos slidingSin fullCos fullSin).1
  let mut hidden := inputsEmbeds
  for hL : i in [:cfg.num_hidden_layers] do
    have hi : i < cfg.num_hidden_layers := by have := hL.upper; simpa using this
    let layer := m.layers.get ⟨i, hi⟩
    let perLayer := extractPerLayerInput? cfg perLayerInputs ⟨i, hi⟩
    hidden := Gemma4Layer.forward cfg layer hidden slidingCos slidingSin fullCos fullSin perLayer
  return m.norm.forward3d hidden

def forward {batch seq : Nat}
    (cfg : Config) (m : Gemma4Model (dtype := dtype) (device := device) cfg) (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let inputsEmbeds := embedTokens cfg m inputIds
  forwardEmbedsCore cfg m inputsEmbeds (computePerLayerInputs cfg m inputIds inputsEmbeds)

def forwardEmbeds {batch seq : Nat}
    (cfg : Config) (m : Gemma4Model (dtype := dtype) (device := device) cfg) (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  forwardEmbedsCore cfg m inputsEmbeds (computePerLayerInputs cfg m inputIds inputsEmbeds)

def forwardEmbedsWithPerLayerInputs {batch seq : Nat}
    (cfg : Config) (m : Gemma4Model (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  forwardEmbedsCore cfg m inputsEmbeds perLayerInputs

end Gemma4Model

structure Gemma4ForCausalLM (cfg : Config) (dtype : DType := .Float32) where
  model : Gemma4Model (dtype := dtype) (device := device) cfg
  lmHead : Tensor { device := device, shape := #[cfg.vocab_size, cfg.hidden_size], dtype := dtype }
  tieWordEmbeddings : Bool := true
  deriving TensorStruct

namespace Gemma4ForCausalLM

def embedTokens {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  m.model.embedTokens cfg inputIds

def forward {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    : Tensor { device := device, shape := #[batch, seq, cfg.vocab_size], dtype := dtype } :=
  let hidden := m.model.forward cfg inputIds
  capLogits cfg (Tensor.linear3d hidden m.lmHead)

def forwardEmbeds {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.vocab_size], dtype := dtype } :=
  let hidden := m.model.forwardEmbeds cfg inputIds inputsEmbeds
  capLogits cfg (Tensor.linear3d hidden m.lmHead)

def forwardEmbedsWithPerLayerInputs {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    : Tensor { device := device, shape := #[batch, seq, cfg.vocab_size], dtype := dtype } :=
  let hidden := m.model.forwardEmbedsWithPerLayerInputs cfg inputsEmbeds perLayerInputs
  capLogits cfg (Tensor.linear3d hidden m.lmHead)

def forwardEmbedsWithPerLayerInputsBidirectionalVision {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (slidingAttnMask : Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 })
    (fullAttnMask : Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 })
    : Tensor { device := device, shape := #[batch, seq, cfg.vocab_size], dtype := dtype } :=
  -- An empty sequence has no K/V to share, so the vision masks change nothing.
  if hSeq : seq = 0 then forwardEmbedsWithPerLayerInputs cfg m inputsEmbeds perLayerInputs else
  let (slidingCos, slidingSin) := Gemma4Model.precomputeSlidingRotary (seq := seq) cfg device
  let (fullCos, fullSin) := Gemma4Model.precomputeFullRotary (seq := seq) cfg device
  let (hidden, _) := m.model.forwardMaskedPrefill cfg inputsEmbeds perLayerInputs
    (Gemma4Model.initCache (batch := batch) cfg seq device (by omega)) (Nat.le_refl _)
    slidingCos slidingSin fullCos fullSin slidingAttnMask fullAttnMask
  capLogits cfg (Tensor.linear3d hidden m.lmHead)

private def precomputeDecodeRotary {maxLen : Nat}
    (cfg : Config)
    (device : Device)
    : Tensor { device := device, shape := #[maxLen, cfg.half_head_dim], dtype := .Float32 }
      × Tensor { device := device, shape := #[maxLen, cfg.half_head_dim], dtype := .Float32 }
      × Tensor { device := device, shape := #[maxLen, Config.fullHalfHeadDim cfg], dtype := .Float32 }
      × Tensor { device := device, shape := #[maxLen, Config.fullHalfHeadDim cfg], dtype := .Float32 } :=
  let (slCos, slSin) := Gemma4Model.precomputeSlidingRotary cfg device
  let (fullCos, fullSin) := Gemma4Model.precomputeFullRotary cfg device
  (slCos, slSin, fullCos, fullSin)

/-- The logits at the last of a block's `n` positions. -/
private def lastLogits {batch n : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (hn : 0 < n)
    : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype } :=
  let last : Tensor { device := device, shape := #[batch, 1, cfg.hidden_size], dtype := dtype } := Tensor.slice hidden 1 (n - 1) 1
  (capLogits cfg (Tensor.linear3d last m.lmHead)).reshape #[batch, cfg.vocab_size]

/-- The prompt as one block into fresh caches, with each kind's attention edges
from `masks` when given: the logits after it and the filled caches. -/
private def prefill {batch seq maxLen : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (masks : Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }))
    (caches : Gemma4Cache (dtype := dtype) (device := device) cfg batch maxLen 0)
    (fits : seq ≤ maxLen) (hseq : 0 < seq)
    (slidingCosAll slidingSinAll : Tensor { device := device, shape := #[maxLen, cfg.half_head_dim], dtype := .Float32 })
    (fullCosAll fullSinAll : Tensor { device := device, shape := #[maxLen, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (pad : Option (KVCache.Padding batch))
    : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype } ×
      Gemma4Cache (dtype := dtype) (device := device) cfg batch maxLen seq :=
  let (hidden, caches) :=
    match masks with
    | some (slidingMask, fullMask) =>
      m.model.forwardMaskedPrefill cfg inputsEmbeds perLayerInputs caches fits
        slidingCosAll slidingSinAll fullCosAll fullSinAll slidingMask fullMask
    | none =>
      m.model.forwardCached cfg inputsEmbeds perLayerInputs caches (by omega)
        slidingCosAll slidingSinAll fullCosAll fullSinAll pad
  (lastLogits cfg m hidden hseq, Nat.zero_add seq ▸ caches)

/-- The logits after one more token, whose keys and values extend `caches`. -/
private def decodeStep {batch maxLen len : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, 1] cfg.vocab_size device)
    (caches : Gemma4Cache (dtype := dtype) (device := device) cfg batch maxLen len) (hlen : len < maxLen)
    (slidingCosAll slidingSinAll : Tensor { device := device, shape := #[maxLen, cfg.half_head_dim], dtype := .Float32 })
    (fullCosAll fullSinAll : Tensor { device := device, shape := #[maxLen, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (pad : Option (KVCache.Padding batch))
    : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype } ×
      Gemma4Cache (dtype := dtype) (device := device) cfg batch maxLen (len + 1) :=
  let embeds := m.model.embedTokens cfg inputIds
  let (hidden, caches) := m.model.forwardCached cfg embeds (m.model.computePerLayerInputs cfg inputIds embeds)
    caches hlen slidingCosAll slidingSinAll fullCosAll fullSinAll pad
  (lastLogits cfg m hidden (by omega), caches)

private def decodeLoopCached {batch maxLen : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (strategy : SamplingStrategy)
    (eosTokenIds : Array (Fin cfg.vocab_size))
    (pad : Option (KVCache.Padding batch))
    (finished : Tensor { device := device, shape := #[batch], dtype := .Bool })
    (remaining : Nat)
    {curSeq : Nat}
    (cache : Gemma4Cache (dtype := dtype) (device := device) cfg batch maxLen curSeq)
    (lastLogits : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype })
    (slidingCosAll : Tensor { device := device, shape := #[maxLen, cfg.half_head_dim], dtype := .Float32 })
    (slidingSinAll : Tensor { device := device, shape := #[maxLen, cfg.half_head_dim], dtype := .Float32 })
    (fullCosAll : Tensor { device := device, shape := #[maxLen, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (fullSinAll : Tensor { device := device, shape := #[maxLen, Config.fullHalfHeadDim cfg], dtype := .Float32 })
    (onStep : Option (StreamCallback (device := device) batch cfg.vocab_size))
    (generatedSoFar : Nat)
    (curIds : Indices #[batch, curSeq] cfg.vocab_size device)
    (hfit : curSeq + remaining ≤ maxLen)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let ⟨hr⟩ ← if h : remaining ≠ 0 then pure (PLift.up h) else
    return ⟨curSeq, curIds⟩

  let nextTokRaw ← sampleFromLogits lastLogits.toFloat32 strategy cfg.vocab_size.property
  let finished' : Tensor { device := device, shape := #[batch], dtype := .Bool } :=
    if eosTokenIds.isEmpty then
      finished
    else
      Tensor.logicalOr finished (tokenInSet nextTokRaw eosTokenIds)
  let nextTok : Indices #[batch] cfg.vocab_size device :=
    match eosTokenIds[0]? with
    | none => nextTokRaw
    | some eos => applyFinishedEos nextTokRaw finished eos

  match onStep with
  | some cb => cb generatedSoFar nextTok
  | none => pure ()

  let nextCol : Indices #[batch, 1] cfg.vocab_size device := nextTok.reshape #[batch, 1]
  let appended : Indices #[batch, curSeq + 1] cfg.vocab_size device := Indices.cat curIds nextCol 1

  let stop :=
    if eosTokenIds.isEmpty then
      false
    else
      !(Tensor.any (Tensor.logicalNot finished'))
  if hStop : stop || remaining = 1 then
    return ⟨curSeq + 1, appended⟩
  else
    have hMore : 1 < remaining := by
      have h1 : remaining ≠ 1 := fun h => hStop (by simp [h])
      omega
    let (nextLogits, cache') :=
      decodeStep cfg m nextCol cache (by omega) slidingCosAll slidingSinAll fullCosAll fullSinAll pad
    decodeLoopCached
      cfg
      m
      strategy
      eosTokenIds
      pad
      finished'
      (remaining - 1)
      cache'
      nextLogits
      slidingCosAll
      slidingSinAll
      fullCosAll
      fullSinAll
      onStep
      (generatedSoFar + 1)
      appended
      (by omega)
termination_by remaining

/-- Prefill the prompt `inputsEmbeds` (`masks` giving each kind's attention
edges when present) and decode up to `maxNewTokens` tokens. -/
private def generateCore {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (masks : Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }))
    (maxNewTokens : Nat)
    (strategy : SamplingStrategy)
    (eosTokenIds : Array UInt32)
    (onStep : Option (StreamCallback (device := device) batch cfg.vocab_size))
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let eosTokenIds ← IO.ofExcept (eosIndices? eosTokenIds cfg.vocab_size)
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "generate requires non-empty prompt sequence"
  if maxNewTokens == 0 then
    return ⟨seq, inputIds⟩
  let maxLen := seq + maxNewTokens
  let (slidingCosAll, slidingSinAll, fullCosAll, fullSinAll) := precomputeDecodeRotary (maxLen := maxLen) cfg device
  let caches ← Gemma4Model.allocCacheIO cfg batch maxLen device (by omega)
  let (logits, caches) := prefill cfg m inputsEmbeds perLayerInputs masks caches (by omega) hSeq
    slidingCosAll slidingSinAll fullCosAll fullSinAll pad
  let finished0 : Tensor { device := device, shape := #[batch], dtype := .Bool } := Tensor.falseMask (n := batch) device
  decodeLoopCached (maxLen := maxLen) cfg m strategy eosTokenIds pad finished0 maxNewTokens caches logits
    slidingCosAll slidingSinAll fullCosAll fullSinAll onStep 0 inputIds (Nat.le_refl _)

/-- Logits after the prompt and after each token of `forced` but the last: the
prompt is one block and those tokens another. Position `i` of the result scores
the choice of `forced[:, i]`. -/
private def forcedCore {batch seq steps : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (masks : Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }))
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "forcedLogits requires non-empty prompt sequence"
  let ⟨hSteps⟩ ← if h : 0 < steps then pure (PLift.up h) else
    throw <| IO.userError "forcedLogits requires at least one forced token"
  let maxLen := seq + steps
  let (slidingCosAll, slidingSinAll, fullCosAll, fullSinAll) := precomputeDecodeRotary (maxLen := maxLen) cfg device
  let caches ← Gemma4Model.allocCacheIO cfg batch maxLen device (by omega)
  let (logits, caches) := prefill cfg m inputsEmbeds perLayerInputs masks caches (by omega) hSeq
    slidingCosAll slidingSinAll fullCosAll fullSinAll pad
  let first : Tensor { device := device, shape := #[batch, 1, cfg.vocab_size], dtype := dtype } :=
    logits.reshape #[batch, 1, cfg.vocab_size]
  if h1 : steps = 1 then
    return first.reshape #[batch, steps, cfg.vocab_size] (by simp [h1])
  let fed : Indices #[batch, steps - 1] cfg.vocab_size device := forced.slice 1 0 (steps - 1)
  let fedEmbeds := m.model.embedTokens cfg fed
  let (hidden, _) := m.model.forwardCached cfg fedEmbeds (m.model.computePerLayerInputs cfg fed fedEmbeds)
    caches (by omega) slidingCosAll slidingSinAll fullCosAll fullSinAll pad
  let rest := capLogits cfg (Tensor.linear3d hidden m.lmHead)
  have hcount : 1 + (steps - 1) = steps := by omega
  return (Tensor.cat first rest 1).reshape #[batch, steps, cfg.vocab_size] (by simp [hcount])

/-- `forcedCore` with each forced token a decode step, the path `generateCore`
takes. -/
private def forcedByStepCore {batch seq steps : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (masks : Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }))
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "forcedLogitsByStep requires non-empty prompt sequence"
  let ⟨hSteps⟩ ← if h : 0 < steps then pure (PLift.up h) else
    throw <| IO.userError "forcedLogitsByStep requires at least one forced token"
  let maxLen := seq + steps
  let (slidingCosAll, slidingSinAll, fullCosAll, fullSinAll) := precomputeDecodeRotary (maxLen := maxLen) cfg device
  let caches ← Gemma4Model.allocCacheIO cfg batch maxLen device (by omega)
  let (first, caches) := prefill cfg m inputsEmbeds perLayerInputs masks caches (by omega) hSeq
    slidingCosAll slidingSinAll fullCosAll fullSinAll pad
  let step {len : Nat} (tok : Indices #[batch, 1] cfg.vocab_size device)
      (caches : Gemma4Cache (dtype := dtype) (device := device) cfg batch maxLen len) (h : len < maxLen) :=
    decodeStep cfg m tok caches h slidingCosAll slidingSinAll fullCosAll fullSinAll pad
  return Id.run (Inference.forcedByStep step forced hSteps caches first)

def forcedLogits {batch seq steps : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) :=
  let inputsEmbeds := m.model.embedTokens cfg inputIds
  forcedCore cfg m inputsEmbeds (m.model.computePerLayerInputs cfg inputIds inputsEmbeds) none forced pad

/-- `forcedLogits` from explicit input embeddings and per-layer inputs, the
prompt prefilled with `prefillMasks` when given. -/
def forcedLogitsFromEmbedsWithPerLayerInputs {batch seq steps : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (prefillMasks : Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) :=
  forcedCore cfg m inputsEmbeds perLayerInputs prefillMasks forced

def forcedLogitsByStep {batch seq steps : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) :=
  let inputsEmbeds := m.model.embedTokens cfg inputIds
  forcedByStepCore cfg m inputsEmbeds (m.model.computePerLayerInputs cfg inputIds inputsEmbeds) none forced pad

/-- `forcedLogitsByStep` from explicit input embeddings and per-layer inputs,
the prompt prefilled with `prefillMasks` when given. -/
def forcedLogitsByStepFromEmbedsWithPerLayerInputs {batch seq steps : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (prefillMasks : Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) :=
  forcedByStepCore cfg m inputsEmbeds perLayerInputs prefillMasks forced

/-- Generation from `inputIds`, whose row `b` starts at `pad[b]` when given
(left padding). -/
def generate {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  let inputsEmbeds := m.model.embedTokens cfg inputIds
  generateCore cfg m inputIds inputsEmbeds (m.model.computePerLayerInputs cfg inputIds inputsEmbeds) none
    maxNewTokens strategy eosTokenIds none pad

def generateFromEmbeds {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generateCore cfg m inputIds inputsEmbeds (m.model.computePerLayerInputs cfg inputIds inputsEmbeds) none
    maxNewTokens strategy eosTokenIds none

def generateFromEmbedsWithPerLayerInputs {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (prefillMasks : Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generateCore cfg m inputIds inputsEmbeds perLayerInputs prefillMasks maxNewTokens strategy eosTokenIds none

def generateStream {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (onStep : StreamCallback (device := device) batch cfg.vocab_size)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  let inputsEmbeds := m.model.embedTokens cfg inputIds
  generateCore cfg m inputIds inputsEmbeds (m.model.computePerLayerInputs cfg inputIds inputsEmbeds) none
    maxNewTokens strategy eosTokenIds (some onStep)

def generateFromEmbedsStream {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (onStep : StreamCallback (device := device) batch cfg.vocab_size)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generateCore cfg m inputIds inputsEmbeds (m.model.computePerLayerInputs cfg inputIds inputsEmbeds) none
    maxNewTokens strategy eosTokenIds (some onStep)

def generateFromEmbedsStreamWithPerLayerInputs {batch seq : Nat}
    (cfg : Config)
    (m : Gemma4ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (perLayerInputs : Option (Tensor { device := device, shape := #[batch, seq, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype := dtype }))
    (onStep : StreamCallback (device := device) batch cfg.vocab_size)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (prefillMasks : Option (Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 } × Tensor { device := device, shape := #[batch, seq, seq], dtype := .Int64 }) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generateCore cfg m inputIds inputsEmbeds perLayerInputs prefillMasks maxNewTokens strategy eosTokenIds (some onStep)

end Gemma4ForCausalLM

end Tyr.Gemma4
