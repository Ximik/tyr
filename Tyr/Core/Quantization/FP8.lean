/-
  Tyr/Core/Quantization/FP8.lean

  Blockwise FP8 dequantization.
-/
import Tyr.Core.Typed
import Tyr.Core.Typed.Neural

namespace Tyr.Quantization.FP8

variable {device : Device}

/-- Proves an FP8 block reshape from the `128 ∣ outDim ∧ 128 ∣ inDim` hypothesis in scope. -/
local macro "fp8_blocks" : tactic => `(tactic| (
  obtain ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ := ‹128 ∣ _ ∧ 128 ∣ _›
  subst ha hb
  simp +zetaDelta [Nat.mul_div_cancel_left _ (by decide : 0 < 128), Nat.mul_assoc, Nat.mul_comm,
    Nat.mul_left_comm]))

/-- `experts` FP8 matrices `[outDim, inDim]` quantized in 128×128 blocks, with
the inverse scale of every block in `scaleDType`. -/
structure Blocks (experts outDim inDim : Nat) (scaleDType : RealFloatingDType) where
  weight : Tensor ⟨#[experts, outDim, inDim], .Float8E4M3FN, device⟩
  scaleInv : Tensor ⟨#[experts, outDim / 128, inDim / 128], scaleDType.val, device⟩

namespace Blocks

/-- Every matrix in `dtype`: each block times its inverse scale in Float32,
converted once. -/
def dequant {experts outDim inDim : Nat} {scaleDType : RealFloatingDType}
    (blocks : Blocks (device := device) experts outDim inDim scaleDType)
    (hBlocks : 128 ∣ outDim ∧ 128 ∣ inDim) (dtype : DType) [DType.RealFloating dtype] :
    Tensor ⟨#[experts, outDim, inDim], dtype, device⟩ :=
  let outBlocks := outDim / 128
  let inBlocks := inDim / 128
  let w := blocks.weight.toFloat32.reshape #[experts, outBlocks, 128, inBlocks, 128] (by fp8_blocks)
  let s := blocks.scaleInv.toFloat32.reshape #[experts, outBlocks, 1, inBlocks, 1]
  let s := s.broadcastTo #[experts, outBlocks, 128, inBlocks, 128]
  ((w * s).reshape #[experts, outDim, inDim] (by fp8_blocks)).castDType dtype

end Blocks

end Tyr.Quantization.FP8
