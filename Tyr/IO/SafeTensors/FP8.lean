import Tyr.IO.SafeTensors.Plan
import Tyr.Core.Quantization.FP8

/-! Plans for weights a checkpoint stores either as they are or FP8-quantized
in 128×128 blocks, with the inverse scale of every block in a second tensor.
Which of the two a weight is shows in the header: the scales are there or not. -/

namespace Tyr.SafeTensors.PlanM

open Tyr.Quantization (dequantizeFP8 dequantizeFP8Experts)

variable {device : Device}

/-- The weight `weight` of shape `lead ++ [outDim, inDim]`, made by `plain` if
the checkpoint has no tensor `scale` and by `quantized` if it has: then both
dimensions must be whole blocks. -/
private def blockScaled {α : Type} (weight scale : String) (lead : Shape) (outDim inDim : Nat)
    (plain : PlanM device (Build α))
    (quantized : (weightDType scaleDType : DType) → 128 ∣ outDim ∧ 128 ∣ inDim → PlanM device (Build α)) :
    PlanM device (Build α) := do
  let some scaleSpec ← stored? scale | plain
  let some weightSpec ← stored? weight | abort (.missing #[weight])
  if h : 128 ∣ outDim ∧ 128 ∣ inDim then
    quantized weightSpec.dtype scaleSpec.dtype h
  else
    expect weight ⟨lead ++ #[outDim, inDim], weightSpec.dtype⟩
    expect scale ⟨lead ++ #[outDim / 128, inDim / 128], scaleSpec.dtype⟩
    abort (.partialBlocks weight (lead ++ #[outDim, inDim]) 128)

/-- The linear weight `weight`, of shape `[outDim, inDim]`, at `dtype`.
Without a tensor `scale` in the checkpoint it is the stored tensor, whose
dtype must be `dtype` unless `cast` converts it. With one it is FP8 in blocks
with inverse scales `scale`: it is dequantized and converted to `dtype`. -/
def linearOrFP8 (weight scale : String) (outDim inDim : Nat) (dtype : DType) (cast : Bool) :
    PlanM device (Build (Tensor ⟨#[outDim, inDim], dtype, device⟩)) :=
  blockScaled weight scale #[] outDim inDim
    (tensorOf #[weight] ⟨#[outDim, inDim], dtype⟩ cast)
    fun weightDType scaleDType h =>
      step ((fun w sc => (dequantizeFP8 w sc h).castDType dtype)
        <$> Step.stored weight ⟨#[outDim, inDim], weightDType⟩
        <*> Step.stored scale ⟨#[outDim / 128, inDim / 128], scaleDType⟩)

/-- `linearOrFP8` for the weights of `experts` experts in one tensor of shape
`[experts, outDim, inDim]`, with scales of shape
`[experts, outDim / 128, inDim / 128]`. -/
def expertsOrFP8 (weight scale : String) (experts outDim inDim : Nat) (dtype : DType) (cast : Bool) : PlanM device (Build (Tensor ⟨#[experts, outDim, inDim], dtype, device⟩)) :=
  blockScaled weight scale #[experts] outDim inDim
    (tensorOf #[weight] ⟨#[experts, outDim, inDim], dtype⟩ cast)
    fun weightDType scaleDType h =>
      step ((fun w sc => (dequantizeFP8Experts w sc h).castDType dtype)
        <$> Step.stored weight ⟨#[experts, outDim, inDim], weightDType⟩
        <*> Step.stored scale ⟨#[experts, outDim / 128, inDim / 128], scaleDType⟩)

end Tyr.SafeTensors.PlanM
