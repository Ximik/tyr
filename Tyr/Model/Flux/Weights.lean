/-
  Tyr/Model/Flux/Weights.lean

  Weight loading for Flux Klein 4B from SafeTensors.
  Maps HuggingFace flux.safetensors weight names to Tyr structure.
-/
import Tyr.Model.Flux.TypedOps
import Tyr.Lib.Checkpoint.Plan
import Tyr.Model.Flux.Config
import Tyr.Model.Flux.Model
open Tyr.Module

namespace Tyr.Flux

variable {device : Device} {dtype : DType} [DType.RealFloating dtype]

open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

/-- The weight `name` with shape `shape` at `dtype`. -/
private def weightPlan (name : String) (shape : Shape) : PlanM device (Build (Tensor ⟨shape, dtype, device⟩)) :=
  tensor name ⟨shape, dtype⟩

/-- A LayerNorm without stored parameters (`elementwise_affine=False`): ones and zeros. -/
private def plainLayerNormPlan (dim : Nat) (eps : Float) : PlanM device (Build (LayerNorm (device := device) dim dtype)) := do
  let weight ← ones ⟨#[dim], dtype⟩
  let bias ← zeros ⟨#[dim], dtype⟩
  return return { weight := ← weight, bias := ← bias, eps := ⟨eps⟩ }

/-- RMSNorm weights in Flux2 format (uses .scale suffix). -/
def rmsNormFlux2Plan (name : String) (dim : Nat) (eps : Float) :
    PlanM device (Build (RMSNorm (device := device) dim dtype)) := do
  let weight ← weightPlan s!"{name}.scale" #[dim]
  return return { weight := Tensor.detach (← weight), eps := ⟨eps⟩ }

/-- QKNorm weights in Flux2 format. -/
def qkNormFlux2Plan (name : String) (head_dim : Nat) (eps : Float) :
    PlanM device (Build (QKNorm (device := device) (dtype := dtype) head_dim)) := do
  let query_norm ← rmsNormFlux2Plan s!"{name}.query_norm" head_dim eps
  let key_norm ← rmsNormFlux2Plan s!"{name}.key_norm" head_dim eps
  return return { query_norm := ← query_norm, key_norm := ← key_norm }

/-- Modulation weights in Flux2 format. -/
def modulationFlux2Plan (name : String) (hidden_size : Nat) (isDouble : Bool) :
    PlanM device (Build (Modulation (device := device) (dtype := dtype) hidden_size isDouble)) := do
  let outDim := if isDouble then 6 * hidden_size else 3 * hidden_size
  let lin ← weightPlan s!"{name}.lin.weight" #[outDim, hidden_size]
  return return { lin := Tensor.detach (← lin) }

/-- SelfAttention weights in Flux2 format. -/
def selfAttentionFlux2Plan (name : String) (hidden_size num_heads head_dim : Nat) (eps : Float) :
    PlanM device (Build (SelfAttention (device := device) (dtype := dtype) hidden_size num_heads head_dim)) := do
  let qkv ← weightPlan s!"{name}.qkv.weight" #[num_heads * head_dim * 3, hidden_size]
  let norm ← qkNormFlux2Plan s!"{name}.norm" head_dim eps
  let proj ← weightPlan s!"{name}.proj.weight" #[hidden_size, num_heads * head_dim]
  return return { qkv := Tensor.detach (← qkv), norm := ← norm, proj := Tensor.detach (← proj) }

/-- SwiGLU MLP weights in Flux2 format: `.0.weight` is the first layer
(gate and up), `.2.weight` the down projection. -/
def swiGLUMLPFlux2Plan (name : String) (hidden_size mlp_hidden : Nat) :
    PlanM device (Build (SwiGLUMLP (device := device) (dtype := dtype) hidden_size mlp_hidden)) := do
  let w1 ← weightPlan s!"{name}.0.weight" #[mlp_hidden * 2, hidden_size]
  let w2 ← weightPlan s!"{name}.2.weight" #[hidden_size, mlp_hidden]
  return return { w1 := Tensor.detach (← w1), w2 := Tensor.detach (← w2) }

/-- DoubleStreamBlock weights in Flux2 format. Its LayerNorms have no stored
parameters; modulation is at model level, not per block. -/
def doubleStreamBlockFlux2Plan (name : String) (cfg : FluxConfig) :
    PlanM device (Build (DoubleStreamBlock (device := device) (dtype := dtype) cfg.hidden_size cfg.num_heads cfg.head_dim (FluxConfig.mlpHiddenDim cfg))) := do
  let mlp_hidden := FluxConfig.mlpHiddenDim cfg
  let img_attn ← selfAttentionFlux2Plan s!"{name}.img_attn" cfg.hidden_size cfg.num_heads cfg.head_dim cfg.eps
  let txt_attn ← selfAttentionFlux2Plan s!"{name}.txt_attn" cfg.hidden_size cfg.num_heads cfg.head_dim cfg.eps
  let img_mlp ← swiGLUMLPFlux2Plan s!"{name}.img_mlp" cfg.hidden_size mlp_hidden
  let txt_mlp ← swiGLUMLPFlux2Plan s!"{name}.txt_mlp" cfg.hidden_size mlp_hidden
  let img_norm1 ← plainLayerNormPlan cfg.hidden_size cfg.eps
  let img_norm2 ← plainLayerNormPlan cfg.hidden_size cfg.eps
  let txt_norm1 ← plainLayerNormPlan cfg.hidden_size cfg.eps
  let txt_norm2 ← plainLayerNormPlan cfg.hidden_size cfg.eps
  return return {
    img_norm1 := ← img_norm1, img_attn := ← img_attn, img_norm2 := ← img_norm2, img_mlp := ← img_mlp
    txt_norm1 := ← txt_norm1, txt_attn := ← txt_attn, txt_norm2 := ← txt_norm2, txt_mlp := ← txt_mlp }

/-- SingleStreamBlock weights in Flux2 format. -/
def singleStreamBlockFlux2Plan (name : String) (cfg : FluxConfig) :
    PlanM device (Build (SingleStreamBlock (device := device) (dtype := dtype) cfg.hidden_size cfg.num_heads cfg.head_dim (FluxConfig.mlpHiddenDim cfg))) := do
  let mlp_hidden := FluxConfig.mlpHiddenDim cfg
  let qkv_dim := cfg.num_heads * cfg.head_dim * 3
  let mlp_in := mlp_hidden * 2  -- SwiGLU takes 2x
  let linear1 ← weightPlan s!"{name}.linear1.weight" #[qkv_dim + mlp_in, cfg.hidden_size]
  let linear2 ← weightPlan s!"{name}.linear2.weight" #[cfg.hidden_size, cfg.num_heads * cfg.head_dim + mlp_hidden]
  let norm ← qkNormFlux2Plan s!"{name}.norm" cfg.head_dim cfg.eps
  let pre_norm ← plainLayerNormPlan cfg.hidden_size cfg.eps
  return return {
    pre_norm := ← pre_norm
    linear1 := Tensor.detach (← linear1)
    linear2 := Tensor.detach (← linear2)
    norm := ← norm }

/-- MLP embedder weights. -/
def mlpEmbedderPlan (name : String) (in_dim hidden_dim : Nat) :
    PlanM device (Build (MLPEmbedder (device := device) (dtype := dtype) in_dim hidden_dim)) := do
  let in_layer ← weightPlan s!"{name}.in_layer.weight" #[hidden_dim, in_dim]
  let out_layer ← weightPlan s!"{name}.out_layer.weight" #[hidden_dim, hidden_dim]
  return return { in_layer := Tensor.detach (← in_layer), out_layer := Tensor.detach (← out_layer) }

/-- The full Flux model at `dtype`. -/
def fluxModelPlan (cfg : FluxConfig) : PlanM device (Build (FluxModel (device := device) cfg dtype)) := do
  let img_in ← weightPlan "img_in.weight" #[cfg.hidden_size, cfg.in_channels]
  let txt_in ← weightPlan "txt_in.weight" #[cfg.hidden_size, cfg.context_in_dim]
  let time_in ← mlpEmbedderPlan "time_in" cfg.time_dim cfg.hidden_size
  let double_stream_modulation_img ← modulationFlux2Plan "double_stream_modulation_img" cfg.hidden_size true
  let double_stream_modulation_txt ← modulationFlux2Plan "double_stream_modulation_txt" cfg.hidden_size true
  let single_stream_modulation ← modulationFlux2Plan "single_stream_modulation" cfg.hidden_size false
  let double_blocks ← vector fun (i : Fin cfg.num_double_layers) =>
    doubleStreamBlockFlux2Plan s!"double_blocks.{i}" cfg
  let single_blocks ← vector fun (i : Fin cfg.num_single_layers) =>
    singleStreamBlockFlux2Plan s!"single_blocks.{i}" cfg
  let final_norm ← plainLayerNormPlan cfg.hidden_size cfg.eps
  let final_linear ← weightPlan "final_layer.linear.weight" #[cfg.in_channels, cfg.hidden_size]
  let final_mod ← weightPlan "final_layer.adaLN_modulation.1.weight" #[cfg.hidden_size * 2, cfg.hidden_size]
  return return {
    img_in := Tensor.detach (← img_in)
    txt_in := Tensor.detach (← txt_in)
    time_in := ← time_in
    double_blocks := ← double_blocks
    single_blocks := ← single_blocks
    double_stream_modulation_img := ← double_stream_modulation_img
    double_stream_modulation_txt := ← double_stream_modulation_txt
    single_stream_modulation := ← single_stream_modulation
    final_layer := {
      norm := ← final_norm
      linear := Tensor.detach (← final_linear)
      modulation := Tensor.detach (← final_mod) } }

/-- Load the full Flux model from SafeTensors, at the stored dtype of `img_in.weight`. -/
def loadFluxModel (path : System.FilePath) (cfg : FluxConfig)
    (device : Device := .CPU) : IO (Σ dtype : RealFloatingDType, FluxModel (device := device) cfg dtype.val) := do
  let src ← Source.open path
  let dtype ← src.floatingDType #["img_in.weight"]
  pure ⟨dtype, ← execute src device (fluxModelPlan (dtype := dtype.val) cfg)⟩

end Tyr.Flux
