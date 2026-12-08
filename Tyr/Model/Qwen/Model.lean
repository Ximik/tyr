/-
  Tyr/Model/Qwen/Model.lean

  Full Qwen3 model for text encoding.

  Shape-indexed activations and weights share a dtype parameter. Normalization
  accumulates in Float32 and restores the input dtype for BF16 checkpoints.
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.Core
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Module.RMSNorm
import Tyr.Model.Qwen.Config
import Tyr.Model.Qwen.Layer
import Tyr.Lib.RoPE
import Tyr.Core.Typed.Indices
import Tyr.Core.TensorStruct.Indexed
open Tyr.Module

namespace Tyr.Qwen

variable {device : Device}
/-- Qwen3 model structure.
    Uses type-level parameters for dimensions. -/
structure Qwen3Model (cfg : QwenConfig) (dtype : DType := .Float32) where
  /-- Token embeddings: [vocab_size, hidden_size] -/
  embed_tokens : Tensor { device := device, shape := #[cfg.vocab_size, cfg.hidden_size], dtype := dtype }
  /-- Transformer layers -/
  layers : Vector (QwenLayer (device := device) cfg.hidden_size cfg.num_attention_heads cfg.num_key_value_heads cfg.head_dim cfg.intermediate_size dtype) cfg.num_hidden_layers
  /-- Final layer norm -/
  norm : RMSNorm (device := device) cfg.hidden_size dtype
  deriving TensorStruct

/-- One layer's key/value cache. -/
abbrev LayerKVCache (cfg : QwenConfig) (dtype : DType) (batch cap len : Nat) :=
  KVCache (device := device) batch cfg.num_key_value_heads cfg.head_dim cap len dtype

/-- The key/value caches of all layers, one per layer. -/
abbrev LayerKVCaches (cfg : QwenConfig) (dtype : DType) (batch cap len : Nat) :=
  IndexedList (fun _ => LayerKVCache (device := device) cfg dtype batch cap len) 0 cfg.num_hidden_layers

/-- Empty caches of capacity `cap`, each layer's with its own storage. -/
def allocKVCachesIO (cfg : QwenConfig) (dtype : DType) (batch cap : Nat) (device : Device)
    [DType.ConstantSupported dtype device] (h : 0 < cap) :
    IO (LayerKVCaches (device := device) cfg dtype batch cap 0) :=
  IndexedList.ofFnM (fun _ => KVCache.allocIO batch cfg.num_key_value_heads cfg.head_dim cap device dtype h)
    0 cfg.num_hidden_layers

namespace Qwen3Model

variable {dtype : DType}
variable [DType.RealFloating dtype]

/-- The final normalized hidden states of a block of `n` positions after the
`len` positions in `caches`, whose keys and values it extends; `cosAll`/`sinAll`
are the rotary rows of every position up to the capacity. -/
def forwardCached {cfg : QwenConfig} {batch maxLen len n : Nat}
    (model : Qwen3Model (device := device) cfg dtype)
    (cosAll : Tensor { device := device, shape := #[maxLen, cfg.half_head_dim], dtype := .Float32 })
    (sinAll : Tensor { device := device, shape := #[maxLen, cfg.half_head_dim], dtype := .Float32 })
    (embeds : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (caches : LayerKVCaches (device := device) cfg dtype batch maxLen len) (fits : len + n ≤ maxLen)
    (pad : Option (KVCache.Padding batch) := none)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      LayerKVCaches (device := device) cfg dtype batch maxLen (len + n) :=
  let cos : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 } := Tensor.slice cosAll 0 len n
  let sin : Tensor { device := device, shape := #[n, cfg.half_head_dim], dtype := .Float32 } := Tensor.slice sinAll 0 len n
  let (hidden, caches) := QwenLayer.forwardCachedAll model.layers cfg.kvHeadsDivide embeds cos sin caches fits pad
  (model.norm.forward3d hidden, caches)

/-- Initialize a Qwen3 model with random weights -/
def init (cfg : QwenConfig) (dtype : DType := .Float32) (device : Device := .CPU) : IO (Qwen3Model (device := device) cfg dtype) := do
  let floating ← IO.ofExcept (DType.realFloating? dtype)
  let _ := floating.down
  -- Token embeddings
  let emb ← Tensor.randn (device := device) #[cfg.vocab_size, cfg.hidden_size]
  let emb := emb.castDType dtype
  let std := 0.02  -- Standard embedding init
  let embed_tokens ← Tensor.parameter (Tensor.mulScalar emb std)

  -- Initialize layers
  let layers ← Vector.ofFnM fun _ =>
    QwenLayer.init (device := device) cfg.hidden_size cfg.num_attention_heads
      cfg.num_key_value_heads cfg.head_dim cfg.intermediate_size cfg.rms_norm_eps dtype

  -- Final norm
  let norm ← Module.RMSNorm.init (device := device) cfg.hidden_size cfg.rms_norm_eps dtype

  pure { embed_tokens, layers, norm }

/-- Forward pass returning hidden states from all layers.
    Input: [batch, seq] token IDs
    Output: Array of [batch, seq, hidden_size] hidden states (one per layer + final)
    Rewritten in functional style to avoid Id.run issues with FFI shape tracking. -/
def forwardWithHiddenStates {batch seq : Nat} (cfg : QwenConfig)
    (model : Qwen3Model (device := device) cfg dtype)
    (input_ids : Indices #[batch, seq] cfg.vocab_size device)
    (cos : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    : Array (Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype }) ×
      Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  -- Embed tokens
  let hidden := Tensor.embedding input_ids model.embed_tokens
  -- Process each layer, accumulating (current_hidden, collected_states)
  let (finalH, hiddenStates) := model.layers.foldl
    (fun (acc : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } × Array (Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })) layer =>
      let (h, states) := acc
      let h' := layer.forward cfg.kvHeadsDivide h cos sin true
      (h', states.push h'))
    (hidden, #[])
  -- Add final normalized state
  let finalHidden : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } := model.norm.forward3d finalH
  (hiddenStates.push finalHidden, finalHidden)

def forwardWithHiddenStatesMasked {batch seq : Nat} (cfg : QwenConfig)
    {maskDtype : DType}
    (model : Qwen3Model (device := device) cfg dtype)
    (input_ids : Indices #[batch, seq] cfg.vocab_size device)
    (cos : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (attn_mask : Tensor ⟨#[batch, seq], maskDtype, device⟩)
    : Array (Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype }) ×
      Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  -- Embed tokens
  let hidden := Tensor.embedding input_ids model.embed_tokens
  -- Process each layer, accumulating (current_hidden, collected_states)
  let (finalH, hiddenStates) := model.layers.foldl
    (fun (acc : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } × Array (Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })) layer =>
      let (h, states) := acc
      let h' := layer.forwardMasked cfg.kvHeadsDivide h cos sin attn_mask true
      (h', states.push h'))
    (hidden, #[])
  -- Add final normalized state
  let finalHidden : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } := model.norm.forward3d finalH
  (hiddenStates.push finalHidden, finalHidden)

/-- Forward pass returning only the final hidden state.
    Input: [batch, seq] token IDs
    Output: [batch, seq, hidden_size]
    Rewritten in functional style to avoid Id.run issues with FFI shape tracking. -/
def forward {batch seq : Nat} (cfg : QwenConfig)
    (model : Qwen3Model (device := device) cfg dtype)
    (input_ids : Indices #[batch, seq] cfg.vocab_size device)
    (cos : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  -- Embed tokens
  let hidden := Tensor.embedding input_ids model.embed_tokens
  -- Process each layer using fold
  let finalH := model.layers.foldl
    (fun h layer => layer.forward cfg.kvHeadsDivide h cos sin true)
    hidden
  -- Final normalization
  model.norm.forward3d finalH

def forwardMasked {batch seq : Nat} (cfg : QwenConfig)
    {maskDtype : DType}
    (model : Qwen3Model (device := device) cfg dtype)
    (input_ids : Indices #[batch, seq] cfg.vocab_size device)
    (cos : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, cfg.half_head_dim], dtype := .Float32 })
    (attn_mask : Tensor ⟨#[batch, seq], maskDtype, device⟩)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  -- Embed tokens
  let hidden := Tensor.embedding input_ids model.embed_tokens
  -- Process each layer using fold
  let finalH := model.layers.foldl
    (fun h layer => layer.forwardMasked cfg.kvHeadsDivide h cos sin attn_mask true)
    hidden
  -- Final normalization
  model.norm.forward3d finalH

end Qwen3Model

end Tyr.Qwen
