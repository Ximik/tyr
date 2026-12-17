import Tyr.Lib.Checkpoint.Plan.Tensors
import Tyr.Core.Quantization.FP8
import Tyr.Core.Quantization.NVFP4

/-! Declarations of quantized weights.

FP8: a weight a checkpoint stores either as it is or quantized in 128×128
blocks, with the inverse scale of every block in a second tensor. Which of the
two a weight is shows in the header: the scales are there or not.

NVFP4, as compressed-tensors stores it: for a matrix named `<prefix>`, the
tensors `<prefix>.weight_packed`, `<prefix>.weight_scale` and
`<prefix>.weight_global_scale`. -/

namespace Tyr.Checkpoint.PlanM

open Tyr.Quantization (FP8.Blocks NVFP4.Bank)

variable {device : Device}

/-- The weight `weight` of shape `lead ++ [outDim, inDim]`, made by `plain` if
the checkpoint has no tensor `scale` and by `quantized` if it has: then both
dimensions must be whole blocks and the scales real floating. -/
private def blockScaled {α : Type} (weight scale : String) (lead : Shape) (outDim inDim : Nat)
    (plain : PlanM device (Build α))
    (quantized : (scaleDType : RealFloatingDType) → 128 ∣ outDim ∧ 128 ∣ inDim →
      PlanM device (Build α)) :
    PlanM device (Build α) := do
  let some (_, scaleSpec) ← firstStored? #[scale] | plain
  let some (_, weightSpec) ← firstStored? #[weight] | abort (.missing #[weight])
  match RealFloatingDType.ofDType? scaleSpec.dtype with
  | .error _ => abort (.dtype scale .realFloating scaleSpec.dtype)
  | .ok scaleDType =>
    if h : 128 ∣ outDim ∧ 128 ∣ inDim then
      quantized scaleDType h
    else
      expect weight ⟨lead ++ #[outDim, inDim], weightSpec.dtype⟩
      expect scale ⟨lead ++ #[outDim / 128, inDim / 128], scaleSpec.dtype⟩
      abort (.partialBlocks weight (lead ++ #[outDim, inDim]) 128)

/-- The linear weight `weight`, of shape `[outDim, inDim]`, at `dtype`.
Without a tensor `scale` in the checkpoint it is the stored tensor converted
to `dtype`. With one it is FP8 in blocks with inverse scales `scale`: it is
dequantized to `dtype`. -/
def linearOrFP8 (weight scale : String) (outDim inDim : Nat) (dtype : DType) [DType.RealFloating dtype] :
    PlanM device (Build (Tensor ⟨#[outDim, inDim], dtype, device⟩)) :=
  blockScaled weight scale #[] outDim inDim
    (tensorOf #[weight] ⟨#[outDim, inDim], dtype⟩)
    fun scaleDType h =>
      step ((fun w sc =>
          let blocks : FP8.Blocks (device := device) 1 outDim inDim scaleDType :=
            { weight := w.reshape #[1, outDim, inDim], scaleInv := sc.reshape #[1, outDim / 128, inDim / 128] }
          (blocks.dequant h dtype).reshape #[outDim, inDim])
        <$> Step.stored weight ⟨#[outDim, inDim], .Float8E4M3FN⟩
        <*> Step.stored scale ⟨#[outDim / 128, inDim / 128], scaleDType.val⟩)

/-- `linearOrFP8` for the weights of `experts` experts in one tensor of shape
`[experts, outDim, inDim]`, with scales of shape
`[experts, outDim / 128, inDim / 128]`. -/
def expertsOrFP8 (weight scale : String) (experts outDim inDim : Nat) (dtype : DType) [DType.RealFloating dtype] :
    PlanM device (Build (Tensor ⟨#[experts, outDim, inDim], dtype, device⟩)) :=
  blockScaled weight scale #[experts] outDim inDim
    (tensorOf #[weight] ⟨#[experts, outDim, inDim], dtype⟩)
    fun scaleDType h =>
      step ((fun w sc => (({ weight := w, scaleInv := sc } : FP8.Blocks (device := device) experts outDim inDim scaleDType).dequant h dtype))
        <$> Step.stored weight ⟨#[experts, outDim, inDim], .Float8E4M3FN⟩
        <*> Step.stored scale ⟨#[experts, outDim / 128, inDim / 128], scaleDType.val⟩)

private def names {count : Nat} (prefixes : Vector String count) (suffix : String) : Vector String count :=
  prefixes.map (s!"{·}.{suffix}")

/-- The NVFP4 matrices named `prefixes`, each `[outFeatures, inFeatures]`,
stacked into one bank and left packed. -/
def nvfp4Bank {count : Nat} (prefixes : Vector String count) (outFeatures inFeatures : Nat) :
    PlanM device (Build (NVFP4.Bank (device := device) count outFeatures inFeatures)) := do
  let packed ← stack (names prefixes "weight_packed") #[outFeatures, inFeatures / 2] .UInt8
  let scale ← stack (names prefixes "weight_scale") #[outFeatures, inFeatures / 16] .Float8E4M3FN
  let global ← stack (names prefixes "weight_global_scale") #[] .Float32
  return return { packed := ← packed, scale := ← scale, global := ← global }

/-- The NVFP4 matrices named `prefixes`, each `[outFeatures, inFeatures]`,
dequantized as they are loaded into one tensor in `dtype`. A plan error
unless `inFeatures` is whole groups of 16 values. -/
def nvfp4Dense {count : Nat} (prefixes : Vector String count) (outFeatures inFeatures : Nat) (dtype : DType) [DType.RealFloating dtype] :
    PlanM device (Build (Tensor ⟨#[count, outFeatures, inFeatures], dtype, device⟩)) :=
  if h16 : 16 ∣ inFeatures then
    step ((fun packed scale global => NVFP4.Bank.dequant { packed, scale, global } h16 dtype)
      <$> Step.stacked (names prefixes "weight_packed") #[outFeatures, inFeatures / 2] .UInt8
      <*> Step.stacked (names prefixes "weight_scale") #[outFeatures, inFeatures / 16] .Float8E4M3FN
      <*> Step.stacked (names prefixes "weight_global_scale") #[] .Float32)
  else
    abort (.partialBlocks s!"{prefixes.toArray}" #[count, outFeatures, inFeatures] 16)

end Tyr.Checkpoint.PlanM
