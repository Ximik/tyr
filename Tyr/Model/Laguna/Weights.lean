/-
  Tyr/Model/Laguna/Weights.lean

  Pretrained weight loading for poolside Laguna text causal-LM
  (Laguna-S-2.1) from HuggingFace SafeTensors (single-file and sharded).

  Each MoE layer's routed experts are read in the storage the configuration
  gives (`Config.routedPacked`, set from the checkpoint's tensor names by
  `Config.loadFromPretrainedDir`).
  Routed experts come in three serializations:

  A. BF16 exports:
     everything is BF16 with standard `modeling_laguna.py` state_dict names,
     and the routed experts are FUSED dense 3-D banks
     `mlp.experts.gate_up_proj` `[E, 2*moeInt, hidden]` (dim 1: first half
     gate, second half up — HF `chunk(2, dim=-1)`) and
     `mlp.experts.down_proj` `[E, hidden, moeInt]`. These load into
     `LagunaDenseExperts` (see MoE.lean).

  B. Real NVFP4 (`poolside/Laguna-S-2.1-NVFP4`, 14 shards):
     non-expert tensors are BF16 with the same standard names; routed experts
     are PER-EXPERT NVFP4-packed
     `mlp.experts.{i}.{gate,up,down}_proj.{weight_packed,weight_scale,weight_global_scale}`
     (U8 `[out, in/2]`, F8_E4M3 `[out, in/16]`, F32 scalar). The 256 experts
     are stacked into the three `NVFP4.Bank`s of `LagunaPackedExperts`.
     Experts stay packed — dequantization happens per-forward in the MoE
     block.

  C. BF16 with per-expert tensors (`poolside/Laguna-XS-2.1`):
     `mlp.experts.{i}.{gate,up,down}_proj.weight` (`[moeInt, hidden]`,
     `[moeInt, hidden]`, `[hidden, moeInt]`), stacked into the dense banks of
     layout A.

  The shared expert is `mlp.shared_expert.{gate,up,down}_proj.weight` in the
  model dtype.

  Ignored checkpoint tensors: `self_attn.{k,v}_scale` (BF16 scalars used by
  vLLM KV quantization) and `*.input_global_scale` (activation quantization
  scales) — the tyr runtime consumes neither.

  Router bias naming: transformers `modeling_laguna.py` stores the
  aux-loss-free selection bias as `mlp.gate.e_score_correction_bias`, while
  the vLLM-trained NVFP4 checkpoint stores it as
  `mlp.experts.e_score_correction_bias` (HF remaps it on load). Both names
  are tried; the bias is optional (absent ⇒ no bias).

  The loader is a plan (`Tyr.IO.SafeTensors.Plan`): every tensor is declared
  against the checkpoint's header, so a missing or misshapen tensor anywhere
  in the model is reported, with all others, before any data is read.
-/
import Tyr.IO.Log
import Tyr.IO.SafeTensors.Execute
import Tyr.Model.Laguna.Model
import Tyr.Core.Util

namespace Tyr.Laguna

variable {device : Device}
open Tyr.Log
open Tyr.SafeTensors (Source PlanM Build)
open Tyr.SafeTensors.PlanM

/-- Candidate names for one checkpoint tensor, tolerant of common
    wrapper prefixes (mirrors the Qwen35 loader). -/
private def nameCandidates (name : String) : Array String :=
  let out : Array String := #[]
  let out := out.pushUnique name
  let out := out.pushUnique s!"language_model.{name}"
  let out := out.pushUnique s!"model.language_model.{name}"
  let out :=
    if name.startsWith "model." then
      let suffix := name.drop 6
      let out := out.pushUnique s!"model.language_model.{suffix}"
      out.pushUnique s!"language_model.{suffix}"
    else
      out
  out

private def freezeStored {shape : Shape} (tensor : SomeDTypeTensor shape device) :
    SomeDTypeTensor shape device := ⟨tensor.1, tensor.2.detach⟩

/-- One attention block (`numHeads` is the per-layer query head count). -/
private def attentionPlan (cfg : Config) (layerIdx numHeads : Nat) (dtype : DType) :
    PlanM device (Build (LagunaAttention (device := device) cfg numHeads dtype)) := do
  let p := s!"model.layers.{layerIdx}.self_attn"
  let q ← tensorOf (nameCandidates s!"{p}.q_proj.weight") ⟨#[numHeads * cfg.head_dim, cfg.hidden_size], dtype⟩
  let k ← tensorOf (nameCandidates s!"{p}.k_proj.weight")
    ⟨#[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size], dtype⟩
  let v ← tensorOf (nameCandidates s!"{p}.v_proj.weight")
    ⟨#[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size], dtype⟩
  let o ← tensorOf (nameCandidates s!"{p}.o_proj.weight") ⟨#[cfg.hidden_size, numHeads * cfg.head_dim], dtype⟩
  let g ← tensorOf (nameCandidates s!"{p}.g_proj.weight") ⟨#[numHeads, cfg.hidden_size], dtype⟩
  let qn ← tensorAnyOf (nameCandidates s!"{p}.q_norm.weight") #[cfg.head_dim]
  let kn ← tensorAnyOf (nameCandidates s!"{p}.k_norm.weight") #[cfg.head_dim]
  return return {
    q_proj := (← q).detach
    k_proj := (← k).detach
    v_proj := (← v).detach
    o_proj := (← o).detach
    g_proj := (← g).detach
    q_norm := freezeStored (← qn)
    k_norm := freezeStored (← kn)
  }

/-- The dense SwiGLU MLP of a `mlp_only_layers` layer. -/
private def denseMLPPlan (cfg : Config) (layerIdx : Fin cfg.num_hidden_layers) (dtype : DType) :
    PlanM device (Build (LagunaMLP (device := device) cfg dtype)) := do
  let p := s!"model.layers.{layerIdx}.mlp"
  let gate ← tensorOf (nameCandidates s!"{p}.gate_proj.weight") ⟨#[cfg.intermediate_size, cfg.hidden_size], dtype⟩
  let up ← tensorOf (nameCandidates s!"{p}.up_proj.weight") ⟨#[cfg.intermediate_size, cfg.hidden_size], dtype⟩
  let down ← tensorOf (nameCandidates s!"{p}.down_proj.weight") ⟨#[cfg.hidden_size, cfg.intermediate_size], dtype⟩
  return return { gate_proj := (← gate).detach, up_proj := (← up).detach, down_proj := (← down).detach }

/-- The NVFP4 projections `{prefixOf i}.{weight_packed,weight_scale,weight_global_scale}`
    for `i < count`, each `[outFeatures, inFeatures]`, stacked into one bank. -/
private def packedBankPlan (count : Nat) (prefixOf : Nat → String) (outFeatures inFeatures : Nat) :
    PlanM device (Build (NVFP4.Bank (device := device) count outFeatures inFeatures)) := do
  let names (suffix : String) := (Array.range count).map fun i => s!"{prefixOf i}.{suffix}"
  let packed ← stack count (names "weight_packed") #[outFeatures, inFeatures / 2] .UInt8
  let scale ← stack count (names "weight_scale") #[outFeatures, inFeatures / 16] .Float8E4M3FN
  let global ← stack count (names "weight_global_scale") #[] .Float32
  return return { packed := ← packed, scale := ← scale, global := ← global }

/-- The routed experts in `dtype`: fused dense banks (layout A) when
    `mlp.experts.gate_up_proj` is present, per-expert weights (layout C) otherwise. -/
private def denseExpertsPlan (p : String) (cfg : Config) (dtype : DType) :
    PlanM device (Build (LagunaDenseExperts (device := device) cfg dtype)) := do
  let e := cfg.num_experts
  let mi := cfg.moe_intermediate_size
  let h := cfg.hidden_size
  if (← firstPresent? (nameCandidates s!"{p}.experts.gate_up_proj")).isSome then
    let gu ← tensorOf (nameCandidates s!"{p}.experts.gate_up_proj") ⟨#[e, 2 * mi, h], dtype⟩
    let down ← tensorOf (nameCandidates s!"{p}.experts.down_proj") ⟨#[e, h, mi], dtype⟩
    -- dim-1 first half gate, second half up (HF `chunk(2, dim=-1)`).
    return do
      let gu ← gu
      return {
        gateProj := (Tensor.reshape (Tensor.slice gu 1 0 mi) #[e, mi, h]).detach
        upProj := (Tensor.reshape (Tensor.slice gu 1 mi mi) #[e, mi, h]).detach
        downProj := (← down).detach }
  else
    let names (proj : String) := (Array.range e).map fun i => s!"{p}.experts.{i}.{proj}.weight"
    let gate ← stack e (names "gate_proj") #[mi, h] dtype
    let up ← stack e (names "up_proj") #[mi, h] dtype
    let down ← stack e (names "down_proj") #[h, mi] dtype
    return return { gateProj := ← gate, upProj := ← up, downProj := ← down }

/-- The sparse MoE block of layer `layerIdx`, its routed experts stored as the
    configuration says. -/
private def sparseMoePlan (cfg : Config) (layerIdx : Fin cfg.num_hidden_layers) (dtype : DType) :
    PlanM device (Build (LagunaSparseMoeBlock (device := device) cfg dtype layerIdx)) := do
  let p := s!"model.layers.{layerIdx}.mlp"
  let e := cfg.num_experts
  let mi := cfg.moe_intermediate_size
  let h := cfg.hidden_size
  let si := cfg.shared_expert_intermediate_size
  let routerW ← tensorAnyOf (nameCandidates s!"{p}.gate.weight") #[e, h]
  -- Optional selection bias; transformers and vLLM-trained checkpoints use
  -- different keys (see module doc).
  let bias ← tensorAnyOf? (nameCandidates s!"{p}.gate.e_score_correction_bias"
      ++ nameCandidates s!"{p}.experts.e_score_correction_bias") #[e]
  let experts ← select (cfg.routedPacked layerIdx)
    (denseExpertsPlan p cfg dtype)
    (do
      let gate ← packedBankPlan e (fun i => s!"{p}.experts.{i}.gate_proj") mi h
      let up ← packedBankPlan e (fun i => s!"{p}.experts.{i}.up_proj") mi h
      let down ← packedBankPlan e (fun i => s!"{p}.experts.{i}.down_proj") h mi
      return return { gate := ← gate, up := ← up, down := ← down })
  let sg ← tensorOf (nameCandidates s!"{p}.shared_expert.gate_proj.weight") ⟨#[si, h], dtype⟩
  let su ← tensorOf (nameCandidates s!"{p}.shared_expert.up_proj.weight") ⟨#[si, h], dtype⟩
  let sd ← tensorOf (nameCandidates s!"{p}.shared_expert.down_proj.weight") ⟨#[h, si], dtype⟩
  return do
    let bias ← bias.mapM id
    return {
      router := { weight := freezeStored (← routerW), eScoreCorrectionBias := bias.map freezeStored }
      experts := ← experts
      shared := { gateProj := (← sg).detach, upProj := (← su).detach, downProj := (← sd).detach } }

/-- Decoder layer `layerIdx`, with the attention and FFN variants its type selects. -/
private def layerPlan (cfg : Config) (layerIdx : Fin cfg.num_hidden_layers) (dtype : DType) :
    PlanM device (Build (LagunaLayer (device := device) cfg dtype layerIdx)) := do
  let p := s!"model.layers.{layerIdx}"
  let inputNorm ← tensorAnyOf (nameCandidates s!"{p}.input_layernorm.weight") #[cfg.hidden_size]
  let postNorm ← tensorAnyOf (nameCandidates s!"{p}.post_attention_layernorm.weight") #[cfg.hidden_size]
  let attn ← select (cfg.isFullAttentionLayer layerIdx)
    (attentionPlan cfg layerIdx cfg.num_attention_heads_sliding dtype)
    (attentionPlan cfg layerIdx cfg.num_attention_heads dtype)
  let ffn ← select (cfg.isMoELayer layerIdx)
    (denseMLPPlan cfg layerIdx dtype)
    (sparseMoePlan cfg layerIdx dtype)
  return return {
    input_layernorm := freezeStored (← inputNorm)
    attn := ← attn
    post_attention_layernorm := freezeStored (← postNorm)
    ffn := ← ffn
  }

namespace LagunaForCausalLM

/-- The plan of the whole model in `dtype`. -/
def plan (cfg : Config) (dtype : DType) :
    PlanM device (Build (LagunaForCausalLM (device := device) cfg dtype)) := do
  let embed ← tensorOf (nameCandidates "model.embed_tokens.weight") ⟨#[cfg.vocab_size, cfg.hidden_size], dtype⟩
  let layers ← dvector (α := LagunaLayer (device := device) cfg dtype) fun i => layerPlan cfg i dtype
  let norm ← tensorAnyOf (nameCandidates "model.norm.weight") #[cfg.hidden_size]
  let lmHead ← tensorOf? (nameCandidates "lm_head.weight") ⟨#[cfg.vocab_size, cfg.hidden_size], dtype⟩
  return do
    let embed := (← embed).detach
    let (lmHead, tieWordEmbeddings) ← match lmHead with
      | some w => pure ((← w).detach, false)
      | none => pure (embed, true)
    return {
      model := { embed_tokens := embed, layers := ← layers, norm := freezeStored (← norm) }
      lmHead, tieWordEmbeddings }

/-- `load`, with the executor's report. -/
def loadWithReport (path : String) (cfg : Config := Config.laguna_s_2_1)
    (device : Device := Device.CPU)
    (log : Handlers := {})
    : IO ((Σ dtype : RealFloatingDType, LagunaForCausalLM (device := device) cfg dtype.val) × SafeTensors.Report) := do
  log.onInfo s!"Loading LagunaForCausalLM from {path}..."
  let src ← Source.open path
  let some embed := src.find? (nameCandidates "model.embed_tokens.weight")
    | throw <| IO.userError s!"{path}: no token embedding (model.embed_tokens.weight)"
  let some spec := src.spec? embed | throw <| IO.userError s!"{path}: no stored spec for {embed}"
  let floating ← IO.ofExcept (DType.realFloating? spec.dtype)
  let (model, report) ← SafeTensors.execute src device (plan cfg spec.dtype) (log := log)
  if model.tieWordEmbeddings then log.onInfo "  lm_head.weight not found; tying to embeddings."
  log.onInfo s!"Loaded LagunaForCausalLM weights: {report.summary}"
  pure (⟨⟨spec.dtype, floating.down.valid⟩, model⟩, report)

/-- Load a Laguna model from a SafeTensors file or a directory of shards. The
model dtype is the stored dtype of the token embedding. -/
def load (path : String) (cfg : Config := Config.laguna_s_2_1)
    (device : Device := Device.CPU)
    (log : Handlers := {})
    : IO (Σ dtype : RealFloatingDType, LagunaForCausalLM (device := device) cfg dtype.val) :=
  return (← loadWithReport path cfg device log).1

end LagunaForCausalLM

end Tyr.Laguna
