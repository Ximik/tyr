/-
  Tyr/Model/VAE/Weights.lean

  Weight loading for Flux VAE decoder from SafeTensors (HuggingFace Diffusers format).
  Maps ae.safetensors weight names to Tyr structure.

  Diffusers format naming conventions:
  - post_quant_conv is at root level (not under decoder)
  - decoder.conv_norm_out instead of decoder.norm_out
  - decoder.mid_block.resnets.N instead of decoder.mid.block_N
  - decoder.mid_block.attentions.0.to_q instead of decoder.mid.attn_1.q
  - decoder.mid_block.attentions.0.to_out.0 instead of decoder.mid.attn_1.proj_out
  - decoder.up_blocks.N.resnets.M instead of decoder.up.N.block.M
  - decoder.up_blocks.N.upsamplers.0.conv instead of decoder.up.N.upsample.conv
  - conv_shortcut instead of nin_shortcut
  - up_blocks numbered 0→3 (low index = low res), opposite of BFL's 3→0
-/
import Tyr.Model.VAE.TypedOps
import Tyr.Lib.Checkpoint.Plan
import Tyr.Model.VAE.Decoder

namespace Tyr.VAE

variable {device : Device} {dtype : DType}

open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

/-- GroupNorm parameters. -/
def groupNormPlan [DType.RealFloating dtype] (name : String) (num_groups channels : Nat) :
    PlanM device (Build (GroupNormParams (device := device) (dtype := dtype) num_groups channels)) := do
  let weight ← tensor s!"{name}.weight" ⟨#[channels], dtype⟩
  let bias ← tensor s!"{name}.bias" ⟨#[channels], dtype⟩
  return return { weight := Tensor.detach (← weight), bias := Tensor.detach (← bias) }

/-- Conv2d parameters. -/
def conv2dPlan [DType.RealFloating dtype] (name : String) (in_ch out_ch kernel_size padding : Nat) :
    PlanM device (Build (Conv2dParams (device := device) (dtype := dtype) in_ch out_ch kernel_size padding)) := do
  let weight ← tensor s!"{name}.weight" ⟨#[out_ch, in_ch, kernel_size, kernel_size], dtype⟩
  let bias ← tensor s!"{name}.bias" ⟨#[out_ch], dtype⟩
  return return { weight := Tensor.detach (← weight), bias := Tensor.detach (← bias) }

/-- A linear layer (`[out_ch, in_ch]` weight) as the equivalent 1x1 convolution. -/
def linearAsConv1x1Plan [DType.RealFloating dtype] (name : String) (in_ch out_ch : Nat) :
    PlanM device (Build (Conv2dParams (device := device) (dtype := dtype) in_ch out_ch 1 0)) := do
  let weight ← tensor s!"{name}.weight" ⟨#[out_ch, in_ch], dtype⟩
  let bias ← tensor s!"{name}.bias" ⟨#[out_ch], dtype⟩
  return return {
    weight := Tensor.detach ((← weight).reshape #[out_ch, in_ch, 1, 1] (by simp))
    bias := Tensor.detach (← bias) }

/-- Load a convolution with its stored dtype, checking that bias agrees. -/
def loadConv2d (path : System.FilePath) (name : String)
    (in_ch out_ch kernel_size padding : Nat) (device : Device := .CPU) :
    IO (Σ dtype : RealFloatingDType, Conv2dParams (device := device) in_ch out_ch kernel_size padding dtype.val) := do
  let src ← Source.open path
  let dtype ← src.floatingDType #[s!"{name}.weight"]
  let conv ← execute src device (conv2dPlan (dtype := dtype.val) name in_ch out_ch kernel_size padding)
  pure ⟨dtype, conv⟩

/-- ResnetBlock (same in/out channels) in Diffusers format. -/
def resnetBlockSamePlan [DType.RealFloating dtype] (name : String) (ch : Nat) :
    PlanM device (Build (ResnetBlock (device := device) (dtype := dtype) ch ch)) := do
  let norm1 ← groupNormPlan s!"{name}.norm1" 32 ch
  let conv1 ← conv2dPlan s!"{name}.conv1" ch ch 3 1
  let norm2 ← groupNormPlan s!"{name}.norm2" 32 ch
  let conv2 ← conv2dPlan s!"{name}.conv2" ch ch 3 1
  return return {
    norm1 := ← norm1, conv1 := ← conv1, norm2 := ← norm2, conv2 := ← conv2, nin_shortcut := .identity rfl }

/-- ResnetBlock with channel change (has conv_shortcut) in Diffusers format. -/
def resnetBlockChangePlan [DType.RealFloating dtype] (name : String) (in_ch out_ch : Nat)
    (hne : in_ch ≠ out_ch := by decide) :
    PlanM device (Build (ResnetBlock (device := device) (dtype := dtype) in_ch out_ch)) := do
  let norm1 ← groupNormPlan s!"{name}.norm1" 32 in_ch
  let conv1 ← conv2dPlan s!"{name}.conv1" in_ch out_ch 3 1
  let norm2 ← groupNormPlan s!"{name}.norm2" 32 out_ch
  let conv2 ← conv2dPlan s!"{name}.conv2" out_ch out_ch 3 1
  -- Diffusers uses conv_shortcut instead of nin_shortcut
  let shortcut ← conv2dPlan s!"{name}.conv_shortcut" in_ch out_ch 1 0
  return return {
    norm1 := ← norm1, conv1 := ← conv1, norm2 := ← norm2, conv2 := ← conv2
    nin_shortcut := .conv hne (← shortcut) }

/-- AttnBlock in Diffusers format: group_norm, and to_q, to_k, to_v,
    to_out.0 stored as linear layers. -/
def attnBlockPlan [DType.RealFloating dtype] (name : String) (channels : Nat) :
    PlanM device (Build (AttnBlock (device := device) (dtype := dtype) channels)) := do
  let norm ← groupNormPlan s!"{name}.group_norm" 32 channels
  let q ← linearAsConv1x1Plan s!"{name}.to_q" channels channels
  let k ← linearAsConv1x1Plan s!"{name}.to_k" channels channels
  let v ← linearAsConv1x1Plan s!"{name}.to_v" channels channels
  let proj_out ← linearAsConv1x1Plan s!"{name}.to_out.0" channels channels
  return return { norm := ← norm, q := ← q, k := ← k, v := ← v, proj_out := ← proj_out }

/-- Upsample in Diffusers format. -/
def upsamplePlan [DType.RealFloating dtype] (name : String) (channels : Nat) :
    PlanM device (Build (Upsample (device := device) (dtype := dtype) channels)) := do
  let conv ← conv2dPlan s!"{name}.conv" channels channels 3 1
  return return { conv := ← conv }

/-- The full VAE decoder in HuggingFace Diffusers format. -/
def decoderPlan [DType.RealFloating dtype] : PlanM device (Build (Decoder (device := device) dtype)) := do
  -- Post-quant conv is at root level in Diffusers format
  let post_quant_conv ← conv2dPlan "post_quant_conv" 32 32 1 0
  let conv_in ← conv2dPlan "decoder.conv_in" 32 512 3 1
  -- Middle block: Diffusers uses mid_block.resnets.N and mid_block.attentions.0
  let mid_block_1 ← resnetBlockSamePlan "decoder.mid_block.resnets.0" 512
  let mid_attn ← attnBlockPlan "decoder.mid_block.attentions.0" 512
  let mid_block_2 ← resnetBlockSamePlan "decoder.mid_block.resnets.1" 512
  -- Diffusers up_blocks are numbered opposite to BFL:
  -- up_blocks.0 = lowest res (our up_3), up_blocks.3 = highest res (our up_0)
  let up_3_block_0 ← resnetBlockSamePlan "decoder.up_blocks.0.resnets.0" 512
  let up_3_block_1 ← resnetBlockSamePlan "decoder.up_blocks.0.resnets.1" 512
  let up_3_block_2 ← resnetBlockSamePlan "decoder.up_blocks.0.resnets.2" 512
  let up_3_upsample ← upsamplePlan "decoder.up_blocks.0.upsamplers.0" 512
  let up_2_block_0 ← resnetBlockSamePlan "decoder.up_blocks.1.resnets.0" 512
  let up_2_block_1 ← resnetBlockSamePlan "decoder.up_blocks.1.resnets.1" 512
  let up_2_block_2 ← resnetBlockSamePlan "decoder.up_blocks.1.resnets.2" 512
  let up_2_upsample ← upsamplePlan "decoder.up_blocks.1.upsamplers.0" 512
  let up_1_block_0 ← resnetBlockChangePlan "decoder.up_blocks.2.resnets.0" 512 256
  let up_1_block_1 ← resnetBlockSamePlan "decoder.up_blocks.2.resnets.1" 256
  let up_1_block_2 ← resnetBlockSamePlan "decoder.up_blocks.2.resnets.2" 256
  let up_1_upsample ← upsamplePlan "decoder.up_blocks.2.upsamplers.0" 256
  -- Highest resolution: no upsample.
  let up_0_block_0 ← resnetBlockChangePlan "decoder.up_blocks.3.resnets.0" 256 128
  let up_0_block_1 ← resnetBlockSamePlan "decoder.up_blocks.3.resnets.1" 128
  let up_0_block_2 ← resnetBlockSamePlan "decoder.up_blocks.3.resnets.2" 128
  -- Final layers: Diffusers uses conv_norm_out instead of norm_out
  let norm_out ← groupNormPlan "decoder.conv_norm_out" 32 128
  let conv_out ← conv2dPlan "decoder.conv_out" 128 3 3 1
  return return {
    post_quant_conv := ← post_quant_conv
    conv_in := ← conv_in
    mid_block_1 := ← mid_block_1, mid_attn := ← mid_attn, mid_block_2 := ← mid_block_2
    up_3_block_0 := ← up_3_block_0, up_3_block_1 := ← up_3_block_1, up_3_block_2 := ← up_3_block_2
    up_3_upsample := ← up_3_upsample
    up_2_block_0 := ← up_2_block_0, up_2_block_1 := ← up_2_block_1, up_2_block_2 := ← up_2_block_2
    up_2_upsample := ← up_2_upsample
    up_1_block_0 := ← up_1_block_0, up_1_block_1 := ← up_1_block_1, up_1_block_2 := ← up_1_block_2
    up_1_upsample := ← up_1_upsample
    up_0_block_0 := ← up_0_block_0, up_0_block_1 := ← up_0_block_1, up_0_block_2 := ← up_0_block_2
    norm_out := ← norm_out
    conv_out := ← conv_out }

end Tyr.VAE
