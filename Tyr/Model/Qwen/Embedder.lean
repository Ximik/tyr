/-
  Tyr/Model/Qwen/Embedder.lean

  Flux text embedder using Qwen3.
  Extracts hidden states from specific layers and concatenates them.

  Fully typed: token ids are indices below the vocabulary size, hidden states Float32.
-/
import Tyr.Core.Torch
import Tyr.Core.Typed
import Tyr.Core.Typed.Neural
import Tyr.Model.Qwen.Config
import Tyr.Model.Qwen.Model
import Tyr.Lib.RoPE
open Tyr.RoPE

namespace Tyr.Qwen

variable {device : Device}
/-- Qwen-based text embedder for Flux.
    Extracts hidden states from specified layers and concatenates them. -/
structure QwenFluxEmbedder (cfg : QwenConfig) (max_seq : Nat) where
  private mk ::
  /-- The Qwen3 model -/
  model : Qwen3Model (device := device) cfg
  /-- RoPE cache for position embeddings -/
  ropeCache : RoPECache (device := device) max_seq cfg.half_head_dim
  /-- Decoder layers whose outputs are concatenated, 0-indexed -/
  outputLayers : Array (Fin cfg.num_hidden_layers)

namespace QwenFluxEmbedder

/-- Create a text embedder from a Qwen3 model; `outputLayers` must be nonempty
    and name layers of `cfg`. -/
def fromModel (cfg : QwenConfig) (max_seq : Nat) (model : Qwen3Model (device := device) cfg)
    (outputLayers : Array Nat)
    : IO (QwenFluxEmbedder (device := device) cfg max_seq) := do
  if outputLayers.isEmpty then
    throw <| IO.userError "no output layers"
  let outputLayers ← outputLayers.mapM fun i =>
    if h : i < cfg.num_hidden_layers then pure (⟨i, h⟩ : Fin cfg.num_hidden_layers) else
      throw <| IO.userError s!"output layer {i} is not below num_hidden_layers = {cfg.num_hidden_layers}"
  let ropeCache ← RoPE.RoPECache.init (device := device) max_seq cfg.half_head_dim cfg.rope_theta
  pure { model, ropeCache, outputLayers }

/-- `parts` side by side along the last axis, in order. -/
private def catFeatures {batch seq width k : Nat} {d : DType} {dev : Device}
    (parts : Vector (Tensor ⟨#[batch, seq, width], d, dev⟩) k) :
    Tensor ⟨#[batch, seq, k * width], d, dev⟩ :=
  if h : k = 0 then
    Tensor.empty _ (by simp [h, Shape.numel])
  else
    haveI : NeZero k := ⟨h⟩
    ((Tensor.stack parts).permute #[1, 2, 0, 3]).reshape #[batch, seq, k * width]
      (by simp [Shape.permute, Shape.numel, Nat.mul_assoc])

/-- Encode text tokens to Flux-compatible embeddings: the outputs of
    `outputLayers`, concatenated along the feature axis.
    Input: [batch, seq] token IDs and attention mask
    Output: [batch, seq, outputLayers.size * hidden_size] -/
def encodeMasked {batch seq : Nat} (cfg : QwenConfig) (max_seq : Nat)
    {maskDtype : DType}
    (embedder : QwenFluxEmbedder (device := device) cfg max_seq)
    (input_ids : Indices #[batch, seq] cfg.vocab_size device)
    (attn_mask : Tensor ⟨#[batch, seq], maskDtype, device⟩)
    (hseq : seq ≤ max_seq := by omega)
    : Tensor { device := device, shape := #[batch, seq, embedder.outputLayers.size * cfg.hidden_size], dtype := .Float32 } :=
  let cos := embedder.ropeCache.cos.slice 0 0 seq
  let sin := embedder.ropeCache.sin.slice 0 0 seq
  let states := List.scanl
    (fun h layer => layer.forwardMasked cfg.kvHeadsDivide h cos sin attn_mask true)
    (Tensor.embedding input_ids embedder.model.embed_tokens) embedder.model.layers.toList
  have hStates : states.length = cfg.num_hidden_layers + 1 := by
    simp [states, List.length_scanl]
  let selected := (Vector.ofFn fun (j : Fin embedder.outputLayers.size) =>
    let i := embedder.outputLayers[j]
    states[i.val + 1]'(by omega))
  catFeatures selected

end QwenFluxEmbedder

end Tyr.Qwen
