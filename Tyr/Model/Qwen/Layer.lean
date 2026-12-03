/-
  Tyr/Model/Qwen/Layer.lean

  Transformer layer for Qwen3.
  Pre-norm architecture with RMSNorm.

  Shape-indexed activations and weights share a dtype parameter. Normalization
  accumulates in Float32 and restores the input dtype for BF16 checkpoints.
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.Core
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Module.RMSNorm
import Tyr.Model.Qwen.Config
import Tyr.Lib.Attention
import Tyr.Core.TensorStruct.Indexed
import Tyr.Model.Qwen.MLP
open Tyr.Attention Tyr.Module

namespace Tyr.Qwen

variable {device : Device}
/-- Qwen transformer layer.
    Uses pre-norm architecture with RMSNorm. -/
structure QwenLayer (hidden_size num_heads num_kv_heads head_dim intermediate_size : Nat) (dtype : DType := .Float32) where
  /-- Input layer norm (before attention) -/
  input_layernorm : RMSNorm (device := device) hidden_size dtype
  /-- Self-attention module -/
  self_attn : GroupedQueryAttention (device := device) hidden_size num_heads num_kv_heads head_dim dtype
  /-- Post-attention layer norm (before MLP) -/
  post_attention_layernorm : RMSNorm (device := device) hidden_size dtype
  /-- MLP module -/
  mlp : QwenMLP (device := device) hidden_size intermediate_size dtype
  deriving TensorStruct

namespace QwenLayer

variable {dtype : DType}
variable [DType.RealFloating dtype]

/-- Initialize a transformer layer -/
def init (hidden_size num_heads num_kv_heads head_dim intermediate_size : Nat)
    (eps : Float := 1e-6) (dtype : DType := .Float32)
    (device : Device := .CPU) : IO (QwenLayer (device := device) hidden_size num_heads num_kv_heads head_dim intermediate_size dtype) := do
  let input_layernorm ← Module.RMSNorm.init (device := device) hidden_size eps dtype
  let self_attn ← Attention.GroupedQueryAttention.init (device := device) hidden_size num_heads num_kv_heads head_dim dtype
  let post_attention_layernorm ← Module.RMSNorm.init (device := device) hidden_size eps dtype
  let mlp ← QwenMLP.init (device := device) hidden_size intermediate_size dtype
  pure { input_layernorm, self_attn, post_attention_layernorm, mlp }

/-- Forward pass for a transformer layer.
    Input: [batch, seq, hidden_size]
    Output: [batch, seq, hidden_size]

    Pre-norm: x + attn(norm1(x)) + mlp(norm2(x + attn(...))) -/
def forward {batch seq hidden_size num_heads num_kv_heads half intermediate_size : Nat}
    (layer : QwenLayer (device := device) hidden_size num_heads num_kv_heads (2 * half) intermediate_size dtype)
    (hkv : num_kv_heads ∣ num_heads)
    (x : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[seq, half], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, half], dtype := .Float32 })
    (is_causal : Bool := true)
    : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype } :=
  -- Pre-norm attention
  let residual := x
  let x : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype } := layer.input_layernorm.forward3d x
  let x := layer.self_attn.forward hkv x cos sin is_causal
  let x : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype } := Tensor.add residual x

  -- Pre-norm MLP
  let residual := x
  let x : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype } := layer.post_attention_layernorm.forward3d x
  let x := layer.mlp.forward x
  Tensor.add residual x

/-- `forward` for a block of `n` positions after the `len` positions in
`cache`, whose keys and values it extends. Input/output: `[batch, n, hidden_size]`. -/
def forwardCached {batch n hidden_size num_heads num_kv_heads half intermediate_size cap len : Nat}
    (layer : QwenLayer (device := device) hidden_size num_heads num_kv_heads (2 * half) intermediate_size dtype)
    (hkv : num_kv_heads ∣ num_heads)
    (x : Tensor { device := device, shape := #[batch, n, hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[n, half], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[n, half], dtype := .Float32 })
    (cache : KVCache (device := device) batch num_kv_heads (2 * half) cap len dtype)
    (fits : len + n ≤ cap) (pad : Option (KVCache.Padding batch) := none)
    : Tensor { device := device, shape := #[batch, n, hidden_size], dtype := dtype } ×
      KVCache (device := device) batch num_kv_heads (2 * half) cap (len + n) dtype :=
  let (attnOut, cache) := layer.self_attn.forwardCached hkv (layer.input_layernorm.forward3d x) cos sin cache fits pad
  let h := Tensor.add x attnOut
  (Tensor.add h (layer.mlp.forward (layer.post_attention_layernorm.forward3d h)), cache)

/-- `forwardCached` through `layers` in order, each layer extending its own
cache. -/
def forwardCachedAll {count batch n hidden_size num_heads num_kv_heads half intermediate_size cap len : Nat}
    (layers : Vector (QwenLayer (device := device) hidden_size num_heads num_kv_heads (2 * half) intermediate_size dtype) count)
    (hkv : num_kv_heads ∣ num_heads)
    (x : Tensor { device := device, shape := #[batch, n, hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[n, half], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[n, half], dtype := .Float32 })
    (caches : IndexedList (fun _ => KVCache (device := device) batch num_kv_heads (2 * half) cap len dtype) 0 count)
    (fits : len + n ≤ cap) (pad : Option (KVCache.Padding batch) := none)
    : Tensor { device := device, shape := #[batch, n, hidden_size], dtype := dtype } ×
      IndexedList (fun _ => KVCache (device := device) batch num_kv_heads (2 * half) cap (len + n) dtype) 0 count :=
  let step (i : Nat) (hi : 0 ≤ i ∧ i < 0 + count)
      (cache : KVCache (device := device) batch num_kv_heads (2 * half) cap len dtype) :
      StateM (Tensor { device := device, shape := #[batch, n, hidden_size], dtype := dtype })
        (KVCache (device := device) batch num_kv_heads (2 * half) cap (len + n) dtype) := do
    let (hidden, cache) := layers[i].forwardCached hkv (← get) cos sin cache fits pad
    set hidden
    pure cache
  let (caches, hidden) := (caches.mapMIn step).run x
  (hidden, caches)

def forwardMasked {batch seq hidden_size num_heads num_kv_heads half intermediate_size : Nat}
    {maskDtype : DType}
    (layer : QwenLayer (device := device) hidden_size num_heads num_kv_heads (2 * half) intermediate_size dtype)
    (hkv : num_kv_heads ∣ num_heads)
    (x : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[seq, half], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, half], dtype := .Float32 })
    (attn_mask : Tensor ⟨#[batch, seq], maskDtype, device⟩)
    (is_causal : Bool := true)
    : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype } :=
  -- Pre-norm attention
  let residual := x
  let x : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype } := layer.input_layernorm.forward3d x
  let x := layer.self_attn.forwardMasked hkv x cos sin attn_mask is_causal
  let x : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype } := Tensor.add residual x

  -- Pre-norm MLP
  let residual := x
  let x : Tensor { device := device, shape := #[batch, seq, hidden_size], dtype := dtype } := layer.post_attention_layernorm.forward3d x
  let x := layer.mlp.forward x
  Tensor.add residual x

end QwenLayer

end Tyr.Qwen
