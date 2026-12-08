/-
  Tyr/Model/Qwen35/Weights.lean

  Pretrained weight loading for standalone Qwen3.5 text causal-LM.
  Supports dense and MoE checkpoints from HuggingFace SafeTensors
  (single-file and sharded), with BF16/F32 or FP8 block-quantized weights
  (`<name>.weight` with `<name>.weight_scale_inv`, dequantized per weight as it
  is loaded).

  The loader is a plan (`Tyr.IO.SafeTensors.Plan`).
-/
import Tyr.Core.Typed.Neural
import Tyr.IO.Log
import Tyr.IO.SafeTensors.Execute
import Tyr.Lib.Quantization.FP8
import Tyr.Model.Qwen35.Model
import Tyr.Core.Util

namespace Tyr.Qwen35

variable {device : Device}

open Tyr.Log
open Tyr.Quantization (dequantizeFP8 dequantizeFP8Experts)
open Tyr.SafeTensors (Source PlanM Build Read)
open Tyr.SafeTensors.PlanM

private def freezeStored {shape : Shape} (tensor : SomeDTypeTensor shape device) :
    SomeDTypeTensor shape device := ⟨tensor.1, tensor.2.detach⟩

/-- The dtype FP8 weights are dequantized to on `device`. -/
private def dequantizedDType (device : Device) : DType :=
  match device.kind with
  | .CPU => .Float32
  | .MPS => .BFloat16
  | .CUDA _ => .BFloat16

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

/-- A weight at the model dtype: the stored dtype must be `dtype` unless
`cast`, which converts it once as it is loaded. -/
private def admitPlan (names : Array String) (shape : Shape) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨shape, dtype, device⟩)) :=
  if cast then tensorCastOf names ⟨shape, dtype⟩ else tensorOf names ⟨shape, dtype⟩

/-- `weight`, dequantized with its FP8 block scales `scale` by `dequantize`, at
the model dtype. Without `cast` the dequantized dtype must be the model's. -/
private def fp8Plan (weight scale : String) (shape scaleShape : Shape) (dtype : DType) (cast : Bool)
    (dequantize : RawTensor → RawTensor → RawTensor) :
    PlanM device (Build (Tensor ⟨shape, dtype, device⟩)) := do
  let finalized := dequantizedDType device
  if !cast && finalized != dtype then
    fail (.dtype weight dtype finalized)
    return failed weight
  custom #[{ name := weight, shape, dtype? := none }, { name := scale, shape := scaleShape, dtype? := none }]
    ⟨shape, dtype⟩ fun xs => match xs with
      | #[w, sc] => .ok (RawTensor.castDType (RawTensor.castDType (dequantize w sc) finalized) dtype)
      | _ => .error "expected a weight and its scales"

/-- An FP8 weight whose dimensions are not whole 128-blocks: a plan error,
reported with any mismatch of the weight and its scales against the header. -/
private def blocksFail {α : Type} (weight scale : String) (shape scaleShape : Shape) (dtype : DType) :
    PlanM device (Build α) := do
  let _ ← custom (device := device) #[{ name := weight, shape, dtype? := none },
    { name := scale, shape := scaleShape, dtype? := none }] ⟨shape, dtype⟩ fun _ => .error "unreachable"
  fail (.other s!"{scale}: FP8 block scales need dimensions divisible by 128, got {shape}")
  return failed weight

/-- A linear weight `[outDim, inDim]`: `<base>.weight`, FP8 when the checkpoint
has `<base>.weight_scale_inv`. -/
private def linearPlan (baseName : String) (outDim inDim : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨#[outDim, inDim], dtype, device⟩)) := do
  let bases := nameCandidates baseName
  let some b := ← (bases.findM? fun b => present s!"{b}.weight")
    | fail (.missing (bases.map (· ++ ".weight"))); return failed baseName
  let scale := s!"{b}.weight_scale_inv"
  if !(← present scale) then return ← admitPlan #[s!"{b}.weight"] #[outDim, inDim] dtype cast
  if h : 128 ∣ outDim ∧ 128 ∣ inDim then
    fp8Plan s!"{b}.weight" scale #[outDim, inDim] #[outDim / 128, inDim / 128] dtype cast fun w sc =>
      (dequantizeFP8 (device := device) (Tensor.ofRaw! (σ := ⟨#[outDim, inDim], w.dtype, device⟩) w)
        (Tensor.ofRaw! (σ := ⟨#[outDim / 128, inDim / 128], sc.dtype, device⟩) sc) h).raw
  else
    blocksFail s!"{b}.weight" scale #[outDim, inDim] #[outDim / 128, inDim / 128] dtype

/-- Routed expert weights `[experts, outDim, inDim]`: `<base>` or
`<base>.weight`, FP8 when `<that>.weight_scale_inv` is present. -/
private def expertsPlan (baseName : String) (experts outDim inDim : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨#[experts, outDim, inDim], dtype, device⟩)) := do
  let names := (nameCandidates baseName).flatMap fun b => #[b, s!"{b}.weight"]
  let some w ← firstPresent? names | fail (.missing names); return failed baseName
  let base := if w.endsWith ".weight" then (w.dropEnd 7).toString else w
  let scale := s!"{base}.weight_scale_inv"
  if !(← present scale) then return ← admitPlan #[w] #[experts, outDim, inDim] dtype cast
  if h : 128 ∣ outDim ∧ 128 ∣ inDim then
    fp8Plan w scale #[experts, outDim, inDim] #[experts, outDim / 128, inDim / 128] dtype cast fun wt sc =>
      (dequantizeFP8Experts (device := device)
        (Tensor.ofRaw! (σ := ⟨#[experts, outDim, inDim], wt.dtype, device⟩) wt)
        (Tensor.ofRaw! (σ := ⟨#[experts, outDim / 128, inDim / 128], sc.dtype, device⟩) sc) h).raw
  else
    blocksFail w scale #[experts, outDim, inDim] #[experts, outDim / 128, inDim / 128] dtype

private def rmsNormPlan (baseName : String) (dim : Nat) :
    PlanM device (Build (Qwen35RMSNorm (device := device) dim)) := do
  let w ← tensorAnyOf (nameCandidates s!"{baseName}.weight") #[dim]
  return return Qwen35RMSNorm.fromCheckpointWeight (freezeStored (← w)) 1e-6

private def rmsNormGatedPlan (baseName : String) (dim : Nat) :
    PlanM device (Build (Qwen35RMSNormGated (device := device) dim)) := do
  let w ← tensorAnyOf (nameCandidates s!"{baseName}.weight") #[dim]
  return return { weight := freezeStored (← w), eps := 1e-6 }

private def attentionPlan (cfg : Config) (layerIdx : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen35Attention (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.layers.{layerIdx}.self_attn"
  let q ← linearPlan s!"{p}.q_proj" (cfg.num_attention_heads * cfg.head_dim * 2) cfg.hidden_size dtype cast
  let k ← linearPlan s!"{p}.k_proj" (cfg.num_key_value_heads * cfg.head_dim) cfg.hidden_size dtype cast
  let v ← linearPlan s!"{p}.v_proj" (cfg.num_key_value_heads * cfg.head_dim) cfg.hidden_size dtype cast
  let o ← linearPlan s!"{p}.o_proj" cfg.hidden_size (cfg.num_attention_heads * cfg.head_dim) dtype cast
  let qNorm ← rmsNormPlan s!"{p}.q_norm" cfg.head_dim
  let kNorm ← rmsNormPlan s!"{p}.k_norm" cfg.head_dim
  return return {
    q_proj := (← q).detach, k_proj := (← k).detach, v_proj := (← v).detach, o_proj := (← o).detach
    q_norm := ← qNorm, k_norm := ← kNorm }

private def linearMixerPlan (cfg : Config) (layerIdx : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen35GatedDeltaNet (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.layers.{layerIdx}.linear_attn"
  let inQKV ← linearPlan s!"{p}.in_proj_qkv" (Config.linearConvDim cfg) cfg.hidden_size dtype cast
  let inZ ← linearPlan s!"{p}.in_proj_z" (Config.linearValueDim cfg) cfg.hidden_size dtype cast
  let inB ← linearPlan s!"{p}.in_proj_b" cfg.linear_num_value_heads cfg.hidden_size dtype cast
  let inA ← linearPlan s!"{p}.in_proj_a" cfg.linear_num_value_heads cfg.hidden_size dtype cast
  let convShape := #[Config.linearConvDim cfg, 1, cfg.linear_conv_kernel_dim]
  let convW ← admitPlan (nameCandidates s!"{p}.conv1d.weight") convShape dtype cast
  let biasNames := nameCandidates s!"{p}.conv1d.bias"
  let convB ← if (← firstPresent? biasNames).isSome then
      admitPlan biasNames #[Config.linearConvDim cfg] dtype cast
    else
      made ⟨#[Config.linearConvDim cfg], dtype⟩ fun _ =>
        .ok (RawTensor.castDType (RawTensor.zeros #[Config.linearConvDim cfg] false device) dtype)
  let dtBias ← tensorAnyOf (nameCandidates s!"{p}.dt_bias") #[cfg.linear_num_value_heads]
  let aLog ← tensorAnyOf (nameCandidates s!"{p}.A_log") #[cfg.linear_num_value_heads]
  let norm ← rmsNormGatedPlan s!"{p}.norm" cfg.linear_value_head_dim
  let outProj ← linearPlan s!"{p}.out_proj" cfg.hidden_size (Config.linearValueDim cfg) dtype cast
  return return {
    in_proj_qkv := (← inQKV).detach
    in_proj_z := (← inZ).detach
    in_proj_b := (← inB).detach
    in_proj_a := (← inA).detach
    conv1d_weight := (← convW).detach
    conv1d_bias := (← convB).detach
    dt_bias := (← dtBias).2.toFloat32.detach
    a_log := (← aLog).2.toFloat32.detach
    norm := ← norm
    out_proj := (← outProj).detach }

private def denseMLPPlan (cfg : Config) (layerIdx : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen35MLP (dtype := dtype) (device := device) cfg.hidden_size cfg.intermediate_size)) := do
  let p := s!"model.layers.{layerIdx}.mlp"
  let gate ← linearPlan s!"{p}.gate_proj" cfg.intermediate_size cfg.hidden_size dtype cast
  let up ← linearPlan s!"{p}.up_proj" cfg.intermediate_size cfg.hidden_size dtype cast
  let down ← linearPlan s!"{p}.down_proj" cfg.hidden_size cfg.intermediate_size dtype cast
  return return { gate_proj := (← gate).detach, up_proj := (← up).detach, down_proj := (← down).detach }

private def sparseMoePlan (cfg : Config) (layerIdx : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen35SparseMoeBlock (dtype := dtype) (device := device) cfg)) := do
  let p := s!"model.layers.{layerIdx}.mlp"
  let router ← admitPlan (nameCandidates s!"{p}.gate.weight") #[cfg.num_experts, cfg.hidden_size] dtype cast
  let gu ← expertsPlan s!"{p}.experts.gate_up_proj" cfg.num_experts (2 * cfg.moe_intermediate_size)
    cfg.hidden_size dtype cast
  let down ← expertsPlan s!"{p}.experts.down_proj" cfg.num_experts cfg.hidden_size
    cfg.moe_intermediate_size dtype cast
  let sGate ← linearPlan s!"{p}.shared_expert.gate_proj" cfg.shared_expert_intermediate_size cfg.hidden_size dtype cast
  let sUp ← linearPlan s!"{p}.shared_expert.up_proj" cfg.shared_expert_intermediate_size cfg.hidden_size dtype cast
  let sDown ← linearPlan s!"{p}.shared_expert.down_proj" cfg.hidden_size cfg.shared_expert_intermediate_size dtype cast
  let sharedGate ← linearPlan s!"{p}.shared_expert_gate" 1 cfg.hidden_size dtype cast
  return return {
    router := { weight := (← router).detach }
    experts := { gate_up_proj := (← gu).detach, down_proj := (← down).detach }
    shared_expert := { gate_proj := (← sGate).detach, up_proj := (← sUp).detach, down_proj := (← sDown).detach }
    shared_expert_gate := (← sharedGate).detach }

private def layerPlan (cfg : Config) (layerIdx : Fin cfg.num_hidden_layers) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen35Layer (device := device) cfg dtype layerIdx)) := do
  let p := s!"model.layers.{layerIdx}"
  let inputNorm ← rmsNormPlan s!"{p}.input_layernorm" cfg.hidden_size
  let postNorm ← rmsNormPlan s!"{p}.post_attention_layernorm" cfg.hidden_size
  let mixer ← select (cfg.isFullAttentionLayer layerIdx)
    (linearMixerPlan cfg layerIdx dtype cast) (attentionPlan cfg layerIdx dtype cast)
  let ffn ← select cfg.isMoE (denseMLPPlan cfg layerIdx dtype cast) (sparseMoePlan cfg layerIdx dtype cast)
  return return {
    input_layernorm := ← inputNorm, mixer := ← mixer
    post_attention_layernorm := ← postNorm, ffn := ← ffn }

namespace Qwen35ForCausalLM

/-- The plan of the text model at `dtype`; with `cast`, every weight of
another dtype is converted to it as it is loaded. -/
def plan (cfg : Config) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Qwen35ForCausalLM (device := device) cfg dtype)) := do
  let embed ← admitPlan (nameCandidates "model.embed_tokens.weight") #[cfg.vocab_size, cfg.hidden_size] dtype cast
  let layers ← dvector (α := Qwen35Layer (device := device) cfg dtype) fun i => layerPlan cfg i dtype cast
  let norm ← rmsNormPlan "model.norm" cfg.hidden_size
  let lmHeadNames := #["lm_head.weight", "language_model.lm_head.weight"]
  let lmHead ← if (← firstPresent? lmHeadNames).isSome then
      some <$> admitPlan lmHeadNames #[cfg.vocab_size, cfg.hidden_size] dtype cast
    else pure none
  return do
    let embed := (← embed).detach
    let (lmHead, tieWordEmbeddings) ← match lmHead with
      | some w => pure ((← w).detach, false)
      | none => pure (embed, true)
    return { model := { embed_tokens := embed, layers := ← layers, norm := ← norm }, lmHead, tieWordEmbeddings }

/-- The model dtype: `dtype?`, or else the stored dtype of the embeddings. -/
def modelDType (src : Source) (dtype? : Option RealFloatingDType) : IO RealFloatingDType := do
  if let some dtype := dtype? then return dtype
  let some name := src.find? (nameCandidates "model.embed_tokens.weight")
    | throw <| IO.userError s!"{src.path}: no token embedding (model.embed_tokens.weight)"
  let some spec := src.spec? name | throw <| IO.userError s!"{src.path}: no stored spec for {name}"
  let floating ← IO.ofExcept spec.dtype.realFloating?
  return ⟨spec.dtype, floating.down.valid⟩

/-- `load`, with the executor's report. -/
def loadWithReport (path : String) (cfg : Config := Config.qwen35_9B)
    (device : Device := Device.CPU)
    (log : Handlers := {})
    (dtype? : Option RealFloatingDType := none)
    : IO ((Σ dtype : RealFloatingDType, Qwen35ForCausalLM (device := device) cfg dtype.val) × SafeTensors.Report) := do
  log.onInfo s!"Loading Qwen35ForCausalLM from {path}..."
  let src ← Source.open path
  let dtype ← modelDType src dtype?
  let (model, report) ← SafeTensors.execute src device (plan cfg dtype.val dtype?.isSome) (log := log)
  if model.tieWordEmbeddings then log.onInfo "  lm_head.weight not found; tying to embeddings."
  log.onInfo s!"Loaded Qwen35ForCausalLM weights: {report.summary}"
  pure (⟨dtype, model⟩, report)

/-- Load Qwen3.5 model from a SafeTensors file or a directory of shards. The
model dtype is `dtype?`, every weight of that dtype cast to it once here, or
else the stored dtype of the embeddings, which every such weight must have. -/
def load (path : String) (cfg : Config := Config.qwen35_9B)
    (device : Device := Device.CPU)
    (log : Handlers := {})
    (dtype? : Option RealFloatingDType := none)
    : IO (Σ dtype : RealFloatingDType, Qwen35ForCausalLM (device := device) cfg dtype.val) :=
  return (← loadWithReport path cfg device log dtype?).1

end Qwen35ForCausalLM

end Tyr.Qwen35
