/-
  Tyr/Model/Laguna/Model.lean

  Full poolside Laguna text causal-LM (Laguna-S-2.1, NVFP4 variant):
  gated attention (per-head softplus output gate), dense SwiGLU / sparse MoE
  FFN, interleaved full + sliding-window attention layers, KV caches,
  and cached greedy/sampled generation.

  Mirrors the HuggingFace reference in `modeling_laguna.py` of `poolside/Laguna-XS-2.1` (revision c5f36269)
  (`LagunaAttention`, `LagunaMLP`, `LagunaDecoderLayer`, `LagunaModel`,
  `LagunaForCausalLM`).

  Attention math per layer (H = 48 full / 72 sliding, KV = 8, head_dim = 128,
  no biases anywhere):

    q,k,v      = q_proj/k_proj/v_proj(xn)        xn = input_layernorm output
    q,k        = per-head RMSNorm over head_dim  (q_norm/k_norm, BEFORE rope)
    q,k        = RoPE  (full layers: partial rotary on the first
                        `cfg.rotaryDimFull` = 64 channels with YaRN tables;
                        sliding layers: full-width 128 rotary with plain tables)
    attn       = SDPA, GQA, scale = head_dim^-0.5 (the tyr SDPA default);
                 full layers causal, sliding layers causal + window
                 `cfg.sliding_window` = 512
    gate       = softplus(g_proj(xn).float()).to(bf16)   [B, T, H]
    attn       = attn * gate.unsqueeze(-1)               per-head gate
    out        = o_proj(attn.flatten(-2))

  Layer: `h = x + attn(input_layernorm(x))`;
         `out = h + ffn(post_attention_layernorm(h))` with ffn = dense SwiGLU
  (layers in `cfg.mlp_only_layers`) or `LagunaSparseMoeBlock` (wave 1).

  Deviations from the HF reference (all below BF16 rounding or documented):
  - RMSNorm multiplies by the weight in FP32 and casts back once, instead of
    casting first and multiplying in BF16 (same idiom as Qwen35).
  - The random-init path (`*.init`) synthesizes NVFP4 expert banks from int64
    "bytes" + F32 scales (dequant only needs `toLong`/`toFloat32`); checkpoint
    loading replaces them with real U8 / F8_E4M3 tensors (see Weights.lean).
  - Full prefill uses implicit causal GQA. Sliding attention bounds temporary
    masks and scores by query chunks and reachable window keys. The portable
    dispatcher consults available backends without changing global flags;
    its math fallback avoids materialized K/V head repeats. These bounds apply
    to inference; autograd may retain chunk intermediates for backward.
-/
import Tyr.Model.Laguna.TypedOps
import Tyr.Core.Typed.Inplace
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.DeriveCast
import Tyr.Core.TensorStruct.Indexed
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Attention
import Tyr.Model.Laguna.Config
import Tyr.Model.Laguna.Rope
import Tyr.Model.Laguna.MoE
import Tyr.Lib.Module.Init
import Tyr.Lib.Inference.Generation
import Tyr.Core.Typed.Indices

namespace Tyr.Laguna

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]
open Tyr
open Tyr.Inference Tyr.Model

/-! ## RMSNorm helpers (plain one-centered LagunaRMSNorm) -/

/-- FP32 RMSNorm over the last dim of a 2D tensor, then weight scale.
    Matches HF `LagunaRMSNorm`: `weight * (x / sqrt(mean x² + eps))`. -/
private def rmsNormWeighted2d {n dim : Nat}
    (weight : SomeDTypeTensor #[dim] device)
    (x : Tensor { dtype := dtype, device := device, shape := #[n, dim] })
    (eps : Float)
    : Tensor { dtype := dtype, device := device, shape := #[n, dim] } :=
  let xf : Tensor { dtype := .Float32, device := device, shape := #[n, dim] } := Tensor.toFloat32 x
  let var : Tensor { dtype := .Float32, device := device, shape := #[n, 1] } := Tensor.meanDim (Tensor.mul xf xf) 1 true
  let inv : Tensor { dtype := .Float32, device := device, shape := #[n, 1] } := Tensor.rsqrt (Tensor.addScalar var eps)
  let inv : Tensor { dtype := .Float32, device := device, shape := #[n, dim] } := Tensor.broadcastTo inv #[n, dim]
  let w : Tensor { dtype := .Float32, device := device, shape := #[n, dim] } := Tensor.broadcastTo (Tensor.reshape (Tensor.toFloat32 weight.2) #[1, dim]) #[n, dim]
  Tensor.castLike x (Tensor.mul (Tensor.mul xf inv) w)

/-- FP32 RMSNorm over the last dim of a 3D `[batch, seq, dim]` tensor. -/
private def rmsNormWeighted3d {batch seq dim : Nat}
    (weight : SomeDTypeTensor #[dim] device)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, dim] })
    (eps : Float)
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, dim] } :=
  let flat : Tensor { dtype := dtype, device := device, shape := #[batch * seq, dim] } := Tensor.reshape x #[batch * seq, dim]
  Tensor.reshape (rmsNormWeighted2d weight flat eps) #[batch, seq, dim]

/-- Per-head RMSNorm (q_norm/k_norm) over the head_dim of a 4D
    `[batch, seq, nHeads, headDim]` tensor. -/
private def applyHeadNorm {batch seq nHeads headDim : Nat}
    (weight : SomeDTypeTensor #[headDim] device)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, nHeads, headDim] })
    (eps : Float)
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, nHeads, headDim] } :=
  let flat : Tensor { dtype := dtype, device := device, shape := #[batch * seq * nHeads, headDim] } := Tensor.reshape x #[batch * seq * nHeads, headDim]
  Tensor.reshape (rmsNormWeighted2d weight flat eps) #[batch, seq, nHeads, headDim]

/-! ## Dense SwiGLU MLP (layer 0 / `mlp_only_layers`) -/

/-- Dense SwiGLU MLP for Laguna (`LagunaMLP` in the HF reference). -/
structure LagunaMLP (cfg : Config) (dtype : DType := .Float32) where
  gate_proj : Tensor { dtype := dtype, device := device, shape := #[cfg.intermediate_size, cfg.hidden_size] }
  up_proj : Tensor { dtype := dtype, device := device, shape := #[cfg.intermediate_size, cfg.hidden_size] }
  down_proj : Tensor { dtype := dtype, device := device, shape := #[cfg.hidden_size, cfg.intermediate_size] }
  deriving TensorStruct


namespace LagunaMLP

def init (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (LagunaMLP (device := device) (dtype := dtype) cfg) := do
  let gate ← Module.initWeight (device := device) (dtype := dtype) #[cfg.intermediate_size, cfg.hidden_size] cfg.hidden_size
  let up ← Module.initWeight (device := device) (dtype := dtype) #[cfg.intermediate_size, cfg.hidden_size] cfg.hidden_size
  let down ← Module.initWeight (device := device) (dtype := dtype) #[cfg.hidden_size, cfg.intermediate_size] cfg.intermediate_size
  pure { gate_proj := gate, up_proj := up, down_proj := down }

/-- `down_proj(silu(gate_proj(x)) * up_proj(x))` (`hidden_act = "silu"`). -/
def forward {batch seq : Nat}
    (m : LagunaMLP (device := device) (dtype := dtype) cfg)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] })
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] } :=
  Tensor.linear3d
    (Tensor.mul (Tensor.silu (Tensor.linear3d x m.gate_proj))
      (Tensor.linear3d x m.up_proj)) m.down_proj

end LagunaMLP

/-- 3D convenience wrapper around the wave-1 `LagunaSparseMoeBlock.forward2d`. -/
def LagunaSparseMoeBlock.forward3d {batch seq : Nat}
    (cfg : Config) (hMoE : cfg.isMoE)
    (m : LagunaSparseMoeBlock (device := device) (dtype := dtype) cfg)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] })
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] }) := do
  let flat : Tensor { dtype := dtype, device := device, shape := #[batch * seq, cfg.hidden_size] } := Tensor.reshape x #[batch * seq, cfg.hidden_size]
  let out ← m.forward2d cfg hMoE flat
  pure (Tensor.reshape out #[batch, seq, cfg.hidden_size])

/-! ## Attention -/

/-- Laguna attention block: no QKV bias, per-head Q/K RMSNorm before RoPE,
    per-head softplus output gate (`g_proj`) applied before `o_proj`.

    `numHeads` is the per-layer query head count
    (`cfg.num_attention_heads` on full layers, `cfg.num_attention_heads_sliding`
    on sliding-window layers); KV heads are always `cfg.num_key_value_heads`. -/
structure LagunaAttention (cfg : Config) (numHeads : Nat) (dtype : DType := .Float32) where
  q_proj : Tensor { dtype := dtype, device := device, shape := #[numHeads * cfg.head_dim, cfg.hidden_size] }
  k_proj : Tensor { dtype := dtype, device := device, shape := #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size] }
  v_proj : Tensor { dtype := dtype, device := device, shape := #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size] }
  o_proj : Tensor { dtype := dtype, device := device, shape := #[cfg.hidden_size, numHeads * cfg.head_dim] }
  /-- Per-head gate projection: one softplus gate per head, broadcast over head_dim. -/
  g_proj : Tensor { dtype := dtype, device := device, shape := #[numHeads, cfg.hidden_size] }
  q_norm : SomeDTypeTensor #[cfg.head_dim] device
  k_norm : SomeDTypeTensor #[cfg.head_dim] device
  deriving TensorStruct


namespace LagunaAttention

def init (cfg : Config) (numHeads : Nat) (device : Device := .CPU) (dtype : DType := .Float32) : IO (LagunaAttention (device := device) (dtype := dtype) cfg numHeads) := do
  let q ← Module.initWeight (device := device) (dtype := dtype) #[numHeads * cfg.head_dim, cfg.hidden_size] cfg.hidden_size
  let k ← Module.initWeight (device := device) (dtype := dtype) #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size] cfg.hidden_size
  let v ← Module.initWeight (device := device) (dtype := dtype) #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size] cfg.hidden_size
  let o ← Module.initWeight (device := device) (dtype := dtype) #[cfg.hidden_size, numHeads * cfg.head_dim] (numHeads * cfg.head_dim)
  let g ← Module.initWeight (device := device) (dtype := dtype) #[numHeads, cfg.hidden_size] cfg.hidden_size
  let qn ← Tensor.parameter (Tensor.ones #[cfg.head_dim] (device := device))
  let kn ← Tensor.parameter (Tensor.ones #[cfg.head_dim] (device := device))
  pure {
    q_proj := q
    k_proj := k
    v_proj := v
    o_proj := o
    g_proj := g
    q_norm := qn.packDType
    k_norm := kn.packDType
  }

/-- QKV projection + per-head Q/K RMSNorm + (partial) RoPE.
    `rotaryHalf` is `cfg.half_rotary_dim_full` (32, YaRN) on full-attention layers and
    `cfg.half_rotary_dim_sliding` (64, plain) on sliding-window layers; cos/sin are
    the matching rows sliced from `LagunaRotaryTables`. -/
private def qkvRope {batch seq rotaryHalf numHeads : Nat}
    (cfg : Config)
    (m : LagunaAttention (device := device) (dtype := dtype) cfg numHeads)
    (hrot : 2 * rotaryHalf ≤ cfg.head_dim)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] })
    (cos : Tensor { device := device, shape := #[seq, rotaryHalf], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, rotaryHalf], dtype := .Float32 })
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads, cfg.head_dim] }
      × Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim] }
      × Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim] } :=
  let qFlat : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads * cfg.head_dim] } := Tensor.linear3d x m.q_proj
  let kFlat : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.num_key_value_heads * cfg.head_dim] } := Tensor.linear3d x m.k_proj
  let vFlat : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.num_key_value_heads * cfg.head_dim] } := Tensor.linear3d x m.v_proj
  let q : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads, cfg.head_dim] } :=
    Tensor.reshape qFlat #[batch, seq, numHeads, cfg.head_dim]
  let k : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim] } :=
    Tensor.reshape kFlat #[batch, seq, cfg.num_key_value_heads, cfg.head_dim]
  let v : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim] } :=
    Tensor.reshape vFlat #[batch, seq, cfg.num_key_value_heads, cfg.head_dim]
  -- Per-head Q/K RMSNorm BEFORE RoPE (HF `LagunaAttention`).
  let q := applyHeadNorm m.q_norm q cfg.rms_norm_eps
  let k := applyHeadNorm m.k_norm k cfg.rms_norm_eps
  -- GLM-style rotate-half RoPE; `applyRotaryPartial` passes the tail through
  -- untouched when `2 * rotaryHalf < cfg.head_dim` and degenerates to full-width
  -- rotary when `2 * rotaryHalf == cfg.head_dim` (sliding layers).
  let q := applyRotaryPartial (half := rotaryHalf) q cos sin hrot
  let k := applyRotaryPartial (half := rotaryHalf) k cos sin hrot
  (q, k, v)

/-- Per-head softplus output gate + o_proj:
    `o_proj(softplus(g_proj(xn).float()).to(dtype).unsqueeze(-1) * attn)`. -/
private def gateAndOut {batch seq numHeads : Nat}
    (cfg : Config)
    (m : LagunaAttention (device := device) (dtype := dtype) cfg numHeads)
    (xn : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] })
    (attn : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads, cfg.head_dim] })
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] } :=
  let gateRaw : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads] } := Tensor.linear3d xn m.g_proj
  let gate : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads] } := Tensor.castLike xn (Tensor.softplus (Tensor.toFloat32 gateRaw))
  let gate4 : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads, cfg.head_dim] } :=
    Tensor.broadcastTo (Tensor.unsqueeze gate 3) #[batch, seq, numHeads, cfg.head_dim]
  let gated : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads * cfg.head_dim] } :=
    Tensor.reshape (Tensor.mul attn gate4) #[batch, seq, numHeads * cfg.head_dim]
  Tensor.linear3d gated m.o_proj

/-- Uncached full-sequence forward: implicit causal attention for full layers,
    bounded window attention for sliding layers. -/
def forward {batch seq rotaryHalf numHeads : Nat}
    (cfg : Config)
    (m : LagunaAttention (device := device) (dtype := dtype) cfg numHeads)
    (hkv : cfg.num_key_value_heads ∣ numHeads)
    (hrot : 2 * rotaryHalf ≤ cfg.head_dim)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] })
    (cos : Tensor { device := device, shape := #[seq, rotaryHalf], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, rotaryHalf], dtype := .Float32 })
    (window : Option Nat := none)
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] } :=
  let (q, k, v) := qkvRope cfg m hrot x cos sin
  let qh : Tensor { dtype := dtype, device := device, shape := #[batch, numHeads, seq, cfg.head_dim] } := transposeAttention q
  let kh : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.num_key_value_heads, seq, cfg.head_dim] } := transposeAttention k
  let vh : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.num_key_value_heads, seq, cfg.head_dim] } := transposeAttention v
  let attn : Tensor { dtype := dtype, device := device, shape := #[batch, numHeads, seq, cfg.head_dim] } :=
    match window with
    | some w => Tensor.attentionWindow qh kh vh true true w (_heads := .ofDvd hkv)
    | none => Tensor.attentionGQA qh kh vh true true (_heads := .ofDvd hkv)
  let attn : Tensor { dtype := dtype, device := device, shape := #[batch, seq, numHeads, cfg.head_dim] } := transposeAttention attn
  gateAndOut cfg m x attn

/-- The attention block on `n` positions, whose queries, keys and values (heads
second) go through `attend`, which also returns the updated cache. -/
def forwardCached {batch n rotaryHalf numHeads : Nat} {C : Type}
    (cfg : Config)
    (m : LagunaAttention (device := device) (dtype := dtype) cfg numHeads)
    (hrot : 2 * rotaryHalf ≤ cfg.head_dim)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] })
    (cos sin : Tensor { device := device, shape := #[n, rotaryHalf], dtype := .Float32 })
    (attend : Tensor { dtype := dtype, device := device, shape := #[batch, numHeads, n, cfg.head_dim] } →
      Tensor { dtype := dtype, device := device, shape := #[batch, cfg.num_key_value_heads, n, cfg.head_dim] } →
      Tensor { dtype := dtype, device := device, shape := #[batch, cfg.num_key_value_heads, n, cfg.head_dim] } →
      Tensor { dtype := dtype, device := device, shape := #[batch, numHeads, n, cfg.head_dim] } × C)
    : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] } × C :=
  let (q, k, v) := qkvRope cfg m hrot x cos sin
  let (attn, cache) := attend (transposeAttention q) (transposeAttention k) (transposeAttention v)
  (gateAndOut cfg m x (transposeAttention attn), cache)

end LagunaAttention

/-! ## KV cache -/

/-- A sliding layer's keys and values: a ring of one window, or of `cap` slots
when that is shorter. -/
abbrev SlidingKV (cfg : Config) (batch cap len : Nat) (dtype : DType) :=
  KVCache (device := device) batch cfg.num_key_value_heads cfg.head_dim (min cap cfg.sliding_window) len dtype

/-- A full layer's keys and values, `cap` positions. -/
abbrev FullKV (cfg : Config) (batch cap len : Nat) (dtype : DType) :=
  KVCache (device := device) batch cfg.num_key_value_heads cfg.head_dim cap len dtype

/-- The keys and values of a layer of the given kind. -/
abbrev LayerKV (cfg : Config) (batch cap len : Nat) (dtype : DType) (full : Bool) :=
  Select (SlidingKV (device := device) cfg batch cap len dtype) (FullKV (device := device) cfg batch cap len dtype) full

/-- Every layer's keys and values after `len` positions, of capacity `cap`. -/
abbrev LagunaCache (cfg : Config) (batch cap len : Nat) (dtype : DType := .Float32) :=
  IndexedList (fun i => LayerKV (device := device) cfg batch cap len dtype (cfg.isFullAttentionLayer i))
    0 cfg.num_hidden_layers

/-! ## Decoder layer -/

/-- A layer's feed-forward block: the sparse MoE block on MoE layers
    (`Config.isMoELayer`), the dense MLP otherwise. -/
abbrev LagunaFfn (cfg : Config) (dtype : DType := .Float32) :=
  Select (LagunaMLP (device := device) (dtype := dtype) cfg)
    (LagunaSparseMoeBlock (device := device) (dtype := dtype) cfg)

/-- A layer's attention: full attention on full-attention layers
    (`Config.isFullAttentionLayer`), sliding-window attention otherwise. -/
abbrev LagunaMixer (cfg : Config) (dtype : DType := .Float32) :=
  Select (LagunaAttention (device := device) (dtype := dtype) cfg cfg.num_attention_heads_sliding)
    (LagunaAttention (device := device) (dtype := dtype) cfg cfg.num_attention_heads)

@[match_pattern] abbrev LagunaFfn.dense {device : Device} {cfg : Config} {dtype : DType}
    (mlp : LagunaMLP (device := device) (dtype := dtype) cfg) : LagunaFfn (device := device) cfg dtype false :=
  .ofFalse mlp

@[match_pattern] abbrev LagunaFfn.moe {device : Device} {cfg : Config} {dtype : DType}
    (moe : LagunaSparseMoeBlock (device := device) (dtype := dtype) cfg) : LagunaFfn (device := device) cfg dtype true :=
  .ofTrue moe

@[match_pattern] abbrev LagunaMixer.sliding {device : Device} {cfg : Config} {dtype : DType}
    (a : LagunaAttention (device := device) (dtype := dtype) cfg cfg.num_attention_heads_sliding) :
    LagunaMixer (device := device) cfg dtype false :=
  .ofFalse a

@[match_pattern] abbrev LagunaMixer.full {device : Device} {cfg : Config} {dtype : DType}
    (a : LagunaAttention (device := device) (dtype := dtype) cfg cfg.num_attention_heads) :
    LagunaMixer (device := device) cfg dtype true :=
  .ofTrue a

def LagunaFfn.forward {batch seq : Nat}
    (cfg : Config) (layerIdx : Nat)
    (ffn : LagunaFfn (device := device) cfg dtype (cfg.isMoELayer layerIdx))
    (h : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] })
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] }) :=
  match hMoE : cfg.isMoELayer layerIdx, ffn with
  | false, .dense mlp => pure (mlp.forward h)
  | true, .moe block => block.forward3d cfg ((Bool.and_eq_true _ _).mp hMoE).1 h

/-- Laguna decoder layer `layerIdx`: RMSNorm → attention → residual → RMSNorm →
    FFN → residual. The configuration selects its attention and FFN variants. -/
structure LagunaLayer (cfg : Config) (dtype : DType := .Float32) (layerIdx : Nat) where
  input_layernorm : SomeDTypeTensor #[cfg.hidden_size] device
  attn : LagunaMixer (device := device) cfg dtype (cfg.isFullAttentionLayer layerIdx)
  post_attention_layernorm : SomeDTypeTensor #[cfg.hidden_size] device
  ffn : LagunaFfn (device := device) cfg dtype (cfg.isMoELayer layerIdx)
  deriving TensorStruct


namespace LagunaLayer

/-- Random-init NVFP4 expert bank stand-in for fresh (non-checkpoint) models.
    `packed` banks are random U8 byte pairs and `scale` banks are F32
    (dequant's `toFloat32` is a no-op). Checkpoint loading replaces these
    with real U8 / F8_E4M3 tensors of the same runtime shapes. -/
private def initPackedExperts (cfg : Config) (device : Device := .CPU) : IO (LagunaPackedExperts (device := device) cfg) := do
  let e := cfg.num_experts
  let mi := cfg.moe_intermediate_size
  let h := cfg.hidden_size
  let scaleVal := 0.05
  let gatePacked := (← Tensor.randint 0 256 #[e, mi, h / 2] (device := device)).castDType .UInt8
  let upPacked := (← Tensor.randint 0 256 #[e, mi, h / 2] (device := device)).castDType .UInt8
  let downPacked := (← Tensor.randint 0 256 #[e, h, mi / 2] (device := device)).castDType .UInt8
  let gateScale := Tensor.mulScalar (← Tensor.rand (device := device) #[e, mi, h / 16]) scaleVal
  let upScale := Tensor.mulScalar (← Tensor.rand (device := device) #[e, mi, h / 16]) scaleVal
  let downScale := Tensor.mulScalar (← Tensor.rand (device := device) #[e, h, mi / 16]) scaleVal
  pure {
    gatePacked := gatePacked.packDType
    gateScale := gateScale.packDType
    gateGlobal := (Tensor.ones #[e] (device := device)).packDType
    upPacked := upPacked.packDType
    upScale := upScale.packDType
    upGlobal := (Tensor.ones #[e] (device := device)).packDType
    downPacked := downPacked.packDType
    downScale := downScale.packDType
    downGlobal := (Tensor.ones #[e] (device := device)).packDType
  }

/-- Random-init sparse MoE block (random router + packed-expert stand-ins +
    random shared expert). For fresh models/tests; checkpoint loading
    constructs `LagunaSparseMoeBlock` directly from real tensors. -/
def initSparseMoeBlock (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (LagunaSparseMoeBlock (device := device) (dtype := dtype) cfg) := do
  let routerW ← Module.initWeight (device := device) #[cfg.num_experts, cfg.hidden_size] cfg.hidden_size
  let experts ← initPackedExperts (device := device) cfg
  let sharedGate ← Module.initWeight (device := device) (dtype := dtype) #[cfg.shared_expert_intermediate_size, cfg.hidden_size] cfg.hidden_size
  let sharedUp ← Module.initWeight (device := device) (dtype := dtype) #[cfg.shared_expert_intermediate_size, cfg.hidden_size] cfg.hidden_size
  let sharedDown ← Module.initWeight (device := device) (dtype := dtype) #[cfg.hidden_size, cfg.shared_expert_intermediate_size]
    cfg.shared_expert_intermediate_size
  pure {
    router := { weight := routerW.packDType, eScoreCorrectionBias := none }
    experts := experts
    sharedGateProj := sharedGate
    sharedUpProj := sharedUp
    sharedDownProj := sharedDown
  }

def init (cfg : Config) (layerIdx : Nat) (device : Device := .CPU) (dtype : DType := .Float32) : IO (LagunaLayer (device := device) cfg dtype layerIdx) := do
  let inputNorm ← Tensor.parameter (Tensor.ones #[cfg.hidden_size] (device := device))
  let postNorm ← Tensor.parameter (Tensor.ones #[cfg.hidden_size] (device := device))
  let attn ← Select.build (cfg.isFullAttentionLayer layerIdx)
    (LagunaAttention.init (device := device) (dtype := dtype) cfg cfg.num_attention_heads_sliding)
    (LagunaAttention.init (device := device) (dtype := dtype) cfg cfg.num_attention_heads)
  let ffn ← Select.build (cfg.isMoELayer layerIdx)
    (LagunaMLP.init (device := device) (dtype := dtype) cfg)
    (initSparseMoeBlock (device := device) (dtype := dtype) cfg)
  pure {
    input_layernorm := inputNorm.packDType
    attn := attn
    post_attention_layernorm := postNorm.packDType
    ffn := ffn
  }

/-- Uncached full-sequence layer forward. -/
def forward {batch seq layerIdx : Nat}
    (cfg : Config)
    (layer : LagunaLayer (device := device) cfg dtype layerIdx)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] })
    (tables : LagunaRotaryTables (device := device) cfg seq)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] }) := do
  let h1 := rmsNormWeighted3d layer.input_layernorm x cfg.rms_norm_eps
  let mixed :=
    match cfg.isFullAttentionLayer layerIdx, layer.attn with
    | true, .full a =>
      let cos : Tensor { device := device, shape := #[seq, cfg.half_rotary_dim_full], dtype := .Float32 } := sliceRotaryRows tables.fullCos 0 seq
      let sin : Tensor { device := device, shape := #[seq, cfg.half_rotary_dim_full], dtype := .Float32 } := sliceRotaryRows tables.fullSin 0 seq
      a.forward (rotaryHalf := cfg.half_rotary_dim_full) cfg cfg.kvHeadsDivideFull cfg.rotaryDimFull_le h1 cos sin none
    | false, .sliding a =>
      let cos : Tensor { device := device, shape := #[seq, cfg.half_rotary_dim_sliding], dtype := .Float32 } := sliceRotaryRows tables.slidingCos 0 seq
      let sin : Tensor { device := device, shape := #[seq, cfg.half_rotary_dim_sliding], dtype := .Float32 } := sliceRotaryRows tables.slidingSin 0 seq
      a.forward (rotaryHalf := cfg.half_rotary_dim_sliding) cfg cfg.kvHeadsDivideSliding cfg.rotaryDimSliding_le h1 cos sin (some cfg.sliding_window)
  let h2 := Tensor.add x mixed
  let h3 := rmsNormWeighted3d layer.post_attention_layernorm h2 cfg.rms_norm_eps
  let ffn ← LagunaFfn.forward cfg layerIdx layer.ffn h3
  pure (Tensor.add h2 ffn)

/-- The layer on a block of `n` positions after the `len` in `kv`, which the
block extends; `tables` hold the rotary rows of every position up to `cap`. -/
def forwardCached {batch n cap len layerIdx : Nat}
    (cfg : Config)
    (layer : LagunaLayer (device := device) cfg dtype layerIdx)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] })
    (tables : LagunaRotaryTables (device := device) cfg cap)
    (kv : LayerKV (device := device) cfg batch cap len dtype (cfg.isFullAttentionLayer layerIdx))
    (fits : len + n ≤ cap) (pad : Option (KVCache.Padding batch) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] } ×
      LayerKV (device := device) cfg batch cap (len + n) dtype (cfg.isFullAttentionLayer layerIdx)) := do
  let h1 := rmsNormWeighted3d layer.input_layernorm x cfg.rms_norm_eps
  let (mixed, kv) : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] } ×
      LayerKV (device := device) cfg batch cap (len + n) dtype (cfg.isFullAttentionLayer layerIdx) :=
    match cfg.isFullAttentionLayer layerIdx, layer.attn, kv with
    | true, .full a, .ofTrue kv =>
      let (out, kv) := a.forwardCached (rotaryHalf := cfg.half_rotary_dim_full) cfg cfg.rotaryDimFull_le h1
        (sliceRotaryRows tables.fullCos len n) (sliceRotaryRows tables.fullSin len n)
        fun q k v => kv.attend cfg.kvHeadsDivideFull q k v fits pad
      (out, .ofTrue kv)
    | false, .sliding a, .ofFalse kv =>
      let (out, kv) := a.forwardCached (rotaryHalf := cfg.half_rotary_dim_sliding) cfg cfg.rotaryDimSliding_le h1
        (sliceRotaryRows tables.slidingCos len n) (sliceRotaryRows tables.slidingSin len n)
        fun q k v => kv.attendWindow cfg.kvHeadsDivideSliding q k v pad
      (out, .ofFalse kv)
  let h2 := Tensor.add x mixed
  let h3 := rmsNormWeighted3d layer.post_attention_layernorm h2 cfg.rms_norm_eps
  let ffn ← LagunaFfn.forward cfg layerIdx layer.ffn h3
  pure (Tensor.add h2 ffn, kv)


end LagunaLayer

/-! ## Model -/

/-- Laguna base model: token embedding → `num_hidden_layers` decoder layers →
    final RMSNorm. -/
structure LagunaModel (cfg : Config) (dtype : DType := .Float32) where
  embed_tokens : Tensor { dtype := dtype, device := device, shape := #[cfg.vocab_size, cfg.hidden_size] }
  layers : IndexedList (LagunaLayer (device := device) cfg dtype) 0 cfg.num_hidden_layers
  norm : SomeDTypeTensor #[cfg.hidden_size] device
  deriving TensorStruct


namespace LagunaModel

def init (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (LagunaModel (device := device) (dtype := dtype) cfg) := do
  let floating ← IO.ofExcept (DType.realFloating? dtype)
  let _ := floating.down
  let embRaw ← randnDynamic (device := device) (dtype := dtype) #[cfg.vocab_size, cfg.hidden_size]
  let embedTokens ← Tensor.parameter (Tensor.mulScalar embRaw 0.02)
  let layers ← IndexedList.ofFnM (fun i => LagunaLayer.init (device := device) (dtype := dtype) cfg i) 0 cfg.num_hidden_layers
  let norm ← Tensor.parameter (Tensor.ones #[cfg.hidden_size] (device := device))
  pure { embed_tokens := embedTokens, layers := layers, norm := norm.packDType }

/-- Empty caches of capacity `cap`, each layer's with its own storage. -/
def allocCacheIO (cfg : Config) (batch cap : Nat) (cacheDevice : Device)
    [DType.ConstantSupported dtype cacheDevice] (h : 0 < cap) :
    IO (LagunaCache (device := cacheDevice) (dtype := dtype) cfg batch cap 0) :=
  have hw := cfg.slidingWindowPos
  IndexedList.ofFnM (fun i => Select.build (cfg.isFullAttentionLayer i)
    (KVCache.allocIO batch cfg.num_key_value_heads cfg.head_dim (min cap cfg.sliding_window) cacheDevice dtype (by omega))
    (KVCache.allocIO batch cfg.num_key_value_heads cfg.head_dim cap cacheDevice dtype h))
    0 cfg.num_hidden_layers


/-- Uncached full-sequence forward (token ids → final hidden states).
    RoPE tables are precomputed for `[0, seq)` on the fly. -/
def forward {batch seq : Nat}
    (cfg : Config)
    (m : LagunaModel (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] }) := do
  let x0 : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] } := Tensor.embedding inputIds m.embed_tokens
  let tables ← precomputeRotaryTables cfg seq x0.device
  let h ← m.layers.foldlM (fun h _ layer => layer.forward cfg h tables) x0
  pure (rmsNormWeighted3d m.norm h cfg.rms_norm_eps)

private def tmpZip {m : Type → Type} [Monad m] {α β γ : Nat → Type} (f : (i : Nat) → α i → β i → m (γ i))
    {start count : Nat} : IndexedList α start count → IndexedList β start count → m (IndexedList γ start count)
  | .nil, .nil => pure .nil
  | .cons x xs, .cons y ys => do
    let head ← f _ x y
    pure (.cons head (← tmpZip f xs ys))

/-- The final normalized hidden states of a block of `n` positions after the
`len` in `caches`, which the block extends; `tables` hold the rotary rows of
every position up to `cap`. -/
def forwardCached {batch n cap len : Nat}
    (cfg : Config)
    (m : LagunaModel (device := device) (dtype := dtype) cfg)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] })
    (tables : LagunaRotaryTables (device := device) cfg cap)
    (caches : LagunaCache (device := device) (dtype := dtype) cfg batch cap len)
    (fits : len + n ≤ cap) (pad : Option (KVCache.Padding batch) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] } ×
      LagunaCache (device := device) (dtype := dtype) cfg batch cap (len + n)) := do
  let step (i : Nat) (layer : LagunaLayer (device := device) cfg dtype i)
      (kv : LayerKV (device := device) cfg batch cap len dtype (cfg.isFullAttentionLayer i)) :
      StateT (Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] }) IO
        (LayerKV (device := device) cfg batch cap (len + n) dtype (cfg.isFullAttentionLayer i)) := do
    let (h, kv) ← layer.forwardCached cfg (← get) tables kv fits pad
    set h
    pure kv
  let (caches, h) ← (tmpZip step m.layers caches).run x
  return (rmsNormWeighted3d m.norm h cfg.rms_norm_eps, caches)

end LagunaModel

/-! ## ForCausalLM + generation -/

/-- Full Laguna causal language model (untied `lm_head` by default). -/
structure LagunaForCausalLM (cfg : Config) (dtype : DType := .Float32) where
  model : LagunaModel (device := device) (dtype := dtype) cfg
  lmHead : Tensor { dtype := dtype, device := device, shape := #[cfg.vocab_size, cfg.hidden_size] }
  tieWordEmbeddings : Bool := false
  deriving TensorStruct


namespace LagunaForCausalLM

def init (cfg : Config) (tieWordEmbeddings : Bool := false) (device : Device := .CPU) (dtype : DType := .Float32) : IO (LagunaForCausalLM (device := device) (dtype := dtype) cfg) := do
  let model ← LagunaModel.init (device := device) (dtype := dtype) cfg
  let lmHead ←
    if tieWordEmbeddings then
      pure model.embed_tokens
    else
      Module.initWeight (device := device) (dtype := dtype) #[cfg.vocab_size, cfg.hidden_size] cfg.hidden_size
  pure { model := model, lmHead := lmHead, tieWordEmbeddings := tieWordEmbeddings }

def embedTokens {batch seq : Nat}
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] } :=
  Tensor.embedding inputIds m.model.embed_tokens

/-- Uncached full-sequence forward (token ids → logits). -/
def forward {batch seq : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.vocab_size] }) := do
  let hidden ← m.model.forward cfg inputIds
  pure (Tensor.linear3d hidden m.lmHead)

/-- The logits at the last of a block's `n` positions. -/
private def lastLogits {batch n : Nat}
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (hidden : Tensor { dtype := dtype, device := device, shape := #[batch, n, cfg.hidden_size] }) (hn : 0 < n)
    : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.vocab_size] } :=
  let last : Tensor { dtype := dtype, device := device, shape := #[batch, 1, cfg.hidden_size] } := Tensor.slice hidden 1 (n - 1) 1
  Tensor.reshape (Tensor.linear3d last m.lmHead) #[batch, cfg.vocab_size]

/-- The prompt as one block into fresh caches; the logits after its last position. -/
def prefill {batch seq cap : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (tables : LagunaRotaryTables (device := device) cfg cap)
    (inputsEmbeds : Tensor { dtype := dtype, device := device, shape := #[batch, seq, cfg.hidden_size] })
    (caches : LagunaCache (device := device) (dtype := dtype) cfg batch cap 0)
    (fits : seq ≤ cap) (hseq : 0 < seq) (pad : Option (KVCache.Padding batch) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, cfg.vocab_size] } × LagunaCache (device := device) (dtype := dtype) cfg batch cap seq) := do
  let (hidden, caches) ← m.model.forwardCached cfg inputsEmbeds tables caches (by omega) pad
  return (lastLogits m hidden hseq, Nat.zero_add seq ▸ caches)

/-- The logits after one more token, whose keys and values extend `caches`. -/
def decodeStep {batch cap len : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (tables : LagunaRotaryTables (device := device) cfg cap)
    (tokenEmbed : Tensor { dtype := dtype, device := device, shape := #[batch, 1, cfg.hidden_size] })
    (caches : LagunaCache (device := device) (dtype := dtype) cfg batch cap len) (fits : len < cap)
    (pad : Option (KVCache.Padding batch) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, cfg.vocab_size] } × LagunaCache (device := device) (dtype := dtype) cfg batch cap (len + 1)) := do
  let (hidden, caches) ← m.model.forwardCached cfg tokenEmbed tables caches fits pad
  return (Tensor.reshape (Tensor.linear3d hidden m.lmHead) #[batch, cfg.vocab_size], caches)

private def decodeLoopCached {batch : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    {maxLen : Nat} (tables : LagunaRotaryTables (device := device) cfg maxLen)
    (strategy : SamplingStrategy)
    (eosTokenIds : Array (Fin cfg.vocab_size))
    (pad : Option (KVCache.Padding batch))
    (finished : Tensor { device := device, shape := #[batch], dtype := .Bool })
    (remaining : Nat)
    {curSeq : Nat}
    (caches : LagunaCache (device := device) (dtype := dtype) cfg batch maxLen curSeq)
    (lastLogits : Tensor { dtype := dtype, device := device, shape := #[batch, cfg.vocab_size] })
    (onStep : Option (StreamCallback (device := device) batch cfg.vocab_size))
    (generatedSoFar : Nat)
    (curIds : Indices #[batch, curSeq] cfg.vocab_size device)
    (hfit : curSeq + remaining ≤ maxLen)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let ⟨hr⟩ ← if h : remaining ≠ 0 then pure (PLift.up h) else
    return ⟨curSeq, curIds⟩

  let nextTokRaw ← sampleFromLogits lastLogits.toFloat32 strategy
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
    let (nextLogits, caches) ← decodeStep cfg m tables (m.embedTokens nextCol) caches (by omega) pad
    decodeLoopCached cfg m tables strategy eosTokenIds pad finished' (remaining - 1) caches
      nextLogits onStep (generatedSoFar + 1) appended (by omega)
termination_by remaining

/-- Prefill the prompt `inputIds` and decode up to `maxNewTokens` tokens. -/
private def generateCore {batch seq : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (maxNewTokens : Nat)
    (strategy : SamplingStrategy)
    (eosTokenIds : Array UInt32)
    (onStep : Option (StreamCallback (device := device) batch cfg.vocab_size))
    (pad : Option (Vector (Fin seq) batch))
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let m := TensorStruct.detach m
  let eosTokenIds ← IO.ofExcept (eosIndices? eosTokenIds cfg.vocab_size)
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "generate requires non-empty prompt sequence"
  if maxNewTokens == 0 then
    return ⟨seq, inputIds⟩
  if maxNewTokens > (0xffffffffffffffff : Nat) - seq then
    throw <| IO.userError "Laguna generation length overflow"
  let maxLen := seq + maxNewTokens
  let tables ← precomputeRotaryTables cfg maxLen device
  let caches ← LagunaModel.allocCacheIO cfg batch maxLen device (by omega)
  let (logits, caches) ← prefill cfg m tables (m.embedTokens inputIds) caches (by omega) hSeq pad
  let finished0 : Tensor { device := device, shape := #[batch], dtype := .Bool } := Tensor.falseMask (n := batch) device
  decodeLoopCached cfg m tables strategy eosTokenIds pad finished0 maxNewTokens
    caches logits onStep 0 inputIds (Nat.le_refl _)

/-- Logits after `inputIds` and after each token of `forced` but the last: the
prompt is one block and those tokens another. Position `i` of the result scores
the choice of `forced[:, i]`. -/
def forcedLogits {batch seq steps : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, steps, cfg.vocab_size] }) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let m := TensorStruct.detach m
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "forcedLogits requires non-empty prompt sequence"
  let ⟨hSteps⟩ ← if h : 0 < steps then pure (PLift.up h) else
    throw <| IO.userError "forcedLogits requires at least one forced token"
  let maxLen := seq + steps
  let tables ← precomputeRotaryTables cfg maxLen device
  let caches ← LagunaModel.allocCacheIO cfg batch maxLen device (by omega)
  let (logits, caches) ← prefill cfg m tables (m.embedTokens inputIds) caches (by omega) hSeq pad
  let first : Tensor { dtype := dtype, device := device, shape := #[batch, 1, cfg.vocab_size] } := logits.reshape #[batch, 1, cfg.vocab_size]
  if h1 : steps = 1 then
    return first.reshape #[batch, steps, cfg.vocab_size] (by simp [h1])
  let fed : Indices #[batch, steps - 1] cfg.vocab_size device := forced.slice 1 0 (steps - 1)
  let (hidden, _) ← m.model.forwardCached cfg (m.embedTokens fed) tables caches (by omega) pad
  let rest := Tensor.linear3d hidden m.lmHead
  have hcount : 1 + (steps - 1) = steps := by omega
  return (Tensor.cat first rest 1).reshape #[batch, steps, cfg.vocab_size] (by simp [hcount])

/-- `forcedLogits` with each forced token a decode step, the path `generate`
takes. -/
def forcedLogitsByStep {batch seq steps : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { dtype := dtype, device := device, shape := #[batch, steps, cfg.vocab_size] }) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let m := TensorStruct.detach m
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "forcedLogitsByStep requires non-empty prompt sequence"
  let ⟨hSteps⟩ ← if h : 0 < steps then pure (PLift.up h) else
    throw <| IO.userError "forcedLogitsByStep requires at least one forced token"
  let maxLen := seq + steps
  let tables ← precomputeRotaryTables cfg maxLen device
  let caches ← LagunaModel.allocCacheIO cfg batch maxLen device (by omega)
  let (first, caches) ← prefill cfg m tables (m.embedTokens inputIds) caches (by omega) hSeq pad
  let step {len : Nat} (tok : Indices #[batch, 1] cfg.vocab_size device)
      (caches : LagunaCache (device := device) (dtype := dtype) cfg batch maxLen len) (h : len < maxLen) :=
    decodeStep cfg m tables (m.embedTokens tok) caches h pad
  Inference.forcedByStep step forced hSteps caches first

/-- Greedy/sampled generation from token ids. Terminates when every row is
    finished (`eosTokenIds`, default `cfg.eos_token_ids`) or the
    `maxNewTokens` budget is spent. -/
def generate {batch seq : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := cfg.eos_token_ids)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generateCore cfg m inputIds maxNewTokens strategy eosTokenIds none pad

/-- `generate` with a per-step token callback (streaming). -/
def generateStream {batch seq : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (onStep : StreamCallback (device := device) batch cfg.vocab_size)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := cfg.eos_token_ids)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generateCore cfg m inputIds maxNewTokens strategy eosTokenIds (some onStep) none

/-- Convenience wrapper for greedy generation. -/
def generateGreedy {batch seq : Nat}
    (cfg : Config)
    (m : LagunaForCausalLM (device := device) (dtype := dtype) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (maxNewTokens : Nat := 256)
    (eosTokenIds : Array UInt32 := cfg.eos_token_ids)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generate cfg m inputIds maxNewTokens .greedy eosTokenIds

end LagunaForCausalLM

end Tyr.Laguna
