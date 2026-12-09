import Tyr.IO.SafeTensors.Plan
import Tyr.Lib.Quantization.FP8

/-! Plans for weights a checkpoint stores either as they are or FP8-quantized
in 128×128 blocks, with the inverse scale of every block in a second tensor.
Which of the two a weight is shows in the header: the scales are there or not. -/

namespace Tyr.Quantization

open Tyr.SafeTensors
open Tyr.SafeTensors.PlanM

variable {device : Device}

/-- The weight `weight` of shape `lead ++ [outDim, inDim]` at `dtype`, made by
`plain` if the checkpoint has no tensor `scale` and by `quantized` if it has:
then `dequantized`, the dtype quantized weights are converted to first, must
be `dtype` unless `cast`, and both dimensions must be whole blocks. -/
private def blockScaled {α : Type} (weight scale : String) (lead : Shape) (outDim inDim : Nat)
    (dtype dequantized : DType) (cast : Bool) (plain : PlanM device (Build α))
    (quantized : (weightDType scaleDType : DType) → 128 ∣ outDim ∧ 128 ∣ inDim → PlanM device (Build α)) :
    PlanM device (Build α) := do
  let some scaleSpec ← stored? scale | plain
  let some weightSpec ← stored? weight | abort (.missing #[weight])
  let fits : PlanM device Unit := do
    expect weight ⟨lead ++ #[outDim, inDim], weightSpec.dtype⟩
    expect scale ⟨lead ++ #[outDim / 128, inDim / 128], scaleSpec.dtype⟩
  if h : 128 ∣ outDim ∧ 128 ∣ inDim then
    if !cast && dequantized != dtype then
      fits
      abort (.dtype weight dtype dequantized)
    else
      quantized weightSpec.dtype scaleSpec.dtype h
  else
    fits
    abort (.partialBlocks weight (lead ++ #[outDim, inDim]) 128)

/-- The linear weight `weight`, of shape `[outDim, inDim]`, at `dtype`.
Without a tensor `scale` in the checkpoint it is the stored tensor, whose
dtype must be `dtype` unless `cast` converts it. With one it is FP8 in blocks
with inverse scales `scale`: it is dequantized, converted to `dequantized`
and then to `dtype`; unless `cast`, `dequantized` must be `dtype`. -/
def linearPlan (weight scale : String) (outDim inDim : Nat) (dtype dequantized : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨#[outDim, inDim], dtype, device⟩)) :=
  blockScaled weight scale #[] outDim inDim dtype dequantized cast
    (tensorOf #[weight] ⟨#[outDim, inDim], dtype⟩ cast)
    fun weightDType scaleDType h =>
      step ((fun w sc => ((dequantizeFP8 w sc h).castDType dequantized).castDType dtype)
        <$> Step.stored weight ⟨#[outDim, inDim], weightDType⟩
        <*> Step.stored scale ⟨#[outDim / 128, inDim / 128], scaleDType⟩)

/-- `linearPlan` for the weights of `experts` experts in one tensor of shape
`[experts, outDim, inDim]`, with scales of shape
`[experts, outDim / 128, inDim / 128]`. -/
def expertsPlan (weight scale : String) (experts outDim inDim : Nat) (dtype dequantized : DType)
    (cast : Bool) : PlanM device (Build (Tensor ⟨#[experts, outDim, inDim], dtype, device⟩)) :=
  blockScaled weight scale #[experts] outDim inDim dtype dequantized cast
    (tensorOf #[weight] ⟨#[experts, outDim, inDim], dtype⟩ cast)
    fun weightDType scaleDType h =>
      step ((fun w sc => ((dequantizeFP8Experts w sc h).castDType dequantized).castDType dtype)
        <$> Step.stored weight ⟨#[experts, outDim, inDim], weightDType⟩
        <*> Step.stored scale ⟨#[experts, outDim / 128, inDim / 128], scaleDType⟩)

end Tyr.Quantization
