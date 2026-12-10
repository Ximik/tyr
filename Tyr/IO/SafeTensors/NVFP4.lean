import Tyr.IO.SafeTensors.Plan
import Tyr.Core.Quantization.NVFP4

/-! Plans for NVFP4-packed weights as compressed-tensors stores them: for a
matrix named `<prefix>`, the tensors `<prefix>.weight_packed`,
`<prefix>.weight_scale` and `<prefix>.weight_global_scale`. -/

namespace Tyr.SafeTensors.PlanM

open Tyr.Quantization (NVFP4.Bank)

variable {device : Device}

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
def nvfp4Dense {count : Nat} (prefixes : Vector String count) (outFeatures inFeatures : Nat) (dtype : DType) :
    PlanM device (Build (Tensor ⟨#[count, outFeatures, inFeatures], dtype, device⟩)) :=
  if h16 : 16 ∣ inFeatures then
    step ((fun packed scale global => NVFP4.Bank.dequant { packed, scale, global } h16 dtype)
      <$> Step.stacked (names prefixes "weight_packed") #[outFeatures, inFeatures / 2] .UInt8
      <*> Step.stacked (names prefixes "weight_scale") #[outFeatures, inFeatures / 16] .Float8E4M3FN
      <*> Step.stacked (names prefixes "weight_global_scale") #[] .Float32)
  else
    abort (.partialBlocks s!"{prefixes.toArray}" #[count, outFeatures, inFeatures] 16)

end Tyr.SafeTensors.PlanM
