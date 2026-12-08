/-
  Tyr/Model/Flux/SingleStreamBlock.lean

  Single-stream transformer block for Flux.
  Processes concatenated image and text tokens together.
-/
import Tyr.Model.Flux.TypedOps
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.Core
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Module.LayerNorm
import Tyr.Model.Flux.Config
import Tyr.Model.Flux.RoPE
import Tyr.Model.Flux.Modulation
import Tyr.Model.Flux.QKNorm
open Tyr.Module

namespace Tyr.Flux

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]
/-- Single-stream transformer block.
    Processes concatenated image + text tokens with shared attention.
    Uses fused QKV + MLP projection for efficiency. -/
structure SingleStreamBlock (hidden_size num_heads head_dim mlp_hidden : Nat) (dtype : DType := .Float32) where
  /-- Pre-norm (LayerNorm) -/
  pre_norm : LayerNorm (device := device) hidden_size dtype
  /-- Fused projection for Q, K, V and MLP gate/up
      Q: [hidden, hidden], K: [hidden, hidden], V: [hidden, hidden]
      gate: [mlp_hidden, hidden], up: [mlp_hidden, hidden]
      Total: [hidden * 3 + mlp_hidden * 2, hidden] -/
  linear1 : Tensor { dtype := dtype, device := device, shape := #[num_heads * head_dim * 3 + mlp_hidden * 2, hidden_size] }
  /-- Fused output projection for attention + MLP down
      attn_out: [hidden, hidden], mlp_down: [hidden, mlp_hidden]
      Total: [hidden, hidden + mlp_hidden] -/
  linear2 : Tensor { dtype := dtype, device := device, shape := #[hidden_size, num_heads * head_dim + mlp_hidden] }
  /-- QK normalization -/
  norm : QKNorm (device := device) (dtype := dtype) head_dim
  deriving TensorStruct


namespace SingleStreamBlock

/-- Initialize single-stream block -/
def init (hidden_size num_heads head_dim mlp_hidden : Nat)
    (device : Device := .CPU) (dtype : DType := .Float32) : IO (SingleStreamBlock (device := device) (dtype := dtype) hidden_size num_heads head_dim mlp_hidden) := do
  let floating ← IO.ofExcept (DType.realFloating? dtype)
  let _ := floating.down
  let pre_norm ← initLayerNorm (dtype := dtype) (device := device) hidden_size
  let qkv_dim := num_heads * head_dim * 3
  let mlp_in := mlp_hidden * 2
  let std := Float.sqrt (2.0 / hidden_size.toFloat)

  let l1 ← randomWeight (dtype := dtype) (device := device) #[qkv_dim + mlp_in, hidden_size]
  let l2 ← randomWeight (dtype := dtype) (device := device) #[hidden_size, num_heads * head_dim + mlp_hidden]

  let norm ← QKNorm.init (dtype := dtype) (device := device) head_dim
  pure {
    pre_norm
    linear1 := (← Tensor.parameter (Tensor.mulScalar l1 std))
    linear2 := (← Tensor.parameter (Tensor.mulScalar l2 std))
    norm
  }

/-- Forward pass for single-stream block.
    x: [batch, seq, hidden_size] - concatenated image + text tokens
    pe: RoPE embeddings
    mod: [batch, 3, hidden_size] - shift/scale/gate modulation
    Returns: [batch, seq, hidden_size] -/
def forward {batch seq hidden_size num_heads half mlp_hidden : Nat} [NeZero num_heads]
    (block : SingleStreamBlock (device := device) (dtype := dtype) hidden_size num_heads (2 * half) mlp_hidden)
    (x : Tensor { dtype := dtype, device := device, shape := #[batch, seq, hidden_size] })
    (pe : Tensor { device := device, shape := #[batch, 1, seq, half, 2, 2], dtype := .Float32 })  -- Shape depends on RoPE implementation
    (mod : Tensor { dtype := dtype, device := device, shape := #[batch, 3, hidden_size] })
    : Tensor { dtype := dtype, device := device, shape := #[batch, seq, hidden_size] } :=
  -- Extract shift, scale, gate from modulation
  let mod_shift := modChunk mod 0
  let mod_scale := modChunk mod 1
  let mod_gate := modChunk mod 2

  -- Pre-norm with modulation
  let x_norm := block.pre_norm.forward3d x
  let x_mod := applyModulation x_norm mod_scale mod_shift

  -- Fused QKV + MLP projection
  let qkv_mlp := Tensor.linear3d x_mod block.linear1  -- [batch, seq, qkv_dim + mlp_in]

  -- Split into QKV and MLP parts
  let qkv_dim := num_heads * (2 * half) * 3
  let qkv := Tensor.slice qkv_mlp 2 0 qkv_dim
  let mlp := Tensor.slice qkv_mlp 2 qkv_dim (mlp_hidden * 2)

  -- Reshape QKV
  let qkv := Tensor.reshape qkv #[batch, seq, 3, num_heads, 2 * half]
  let q := Tensor.reshape (Tensor.slice qkv 2 0 1) #[batch, seq, num_heads, 2 * half]
  let k := Tensor.reshape (Tensor.slice qkv 2 1 1) #[batch, seq, num_heads, 2 * half]
  let v := Tensor.reshape (Tensor.slice qkv 2 2 1) #[batch, seq, num_heads, 2 * half]

  -- QK normalization
  let (q, k) := block.norm.forward q k

  -- Apply RoPE
  let q := Flux.applyRope q pe
  let k := Flux.applyRope k pe

  -- Transpose for attention: [batch, num_heads, seq, head_dim]
  let q := transposeAttention q
  let k := transposeAttention k
  let v := transposeAttention v

  -- Scaled dot-product attention (non-causal for diffusion)
  let attn := Tensor.attentionGQA q k v false

  -- Transpose back and reshape
  let attn := fromAttention attn
  let attn := Tensor.reshape attn #[batch, seq, num_heads * (2 * half)]

  -- MLP: SwiGLU
  let mlp := Tensor.reshape mlp #[batch, seq, 2, mlp_hidden]
  let gate := Tensor.reshape (Tensor.slice mlp 2 0 1) #[batch, seq, mlp_hidden]
  let up := Tensor.reshape (Tensor.slice mlp 2 1 1) #[batch, seq, mlp_hidden]
  let mlp_out := Tensor.mul (Tensor.silu gate) up

  -- Concatenate attention and MLP outputs
  let combined : Tensor { dtype := dtype, device := device, shape := #[batch, seq, num_heads * (2 * half) + mlp_hidden] } := Tensor.cat attn mlp_out 2  -- [batch, seq, hidden + mlp_hidden]

  -- Final projection
  let out := Tensor.linear3d combined block.linear2  -- [batch, seq, hidden_size]

  -- Apply gate and residual
  let mod_gate := expandOverSeq seq mod_gate
  Tensor.add x (Tensor.mul mod_gate out)

end SingleStreamBlock

end Tyr.Flux
