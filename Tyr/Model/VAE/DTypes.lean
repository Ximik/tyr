import Tyr.Core.Typed.Promotion
import Tyr.Core.Typed.Tensor

namespace Tyr.VAE

/-- Stored normalization statistics may have independent precision. Their
mathematical promotion must still produce the decoder's activation dtype. -/
structure AutoEncoderDTypes where
  compute : RealFloatingDType
  mean : DType
  meanNumeric : DType.Numeric mean
  variance : RealFloatingDType
  scaled : DType
  scalePromotion : DType.Promotes compute.val variance.val scaled
  offsetPromotion : DType.Promotes scaled mean compute.val

def float32AutoEncoderDTypes : AutoEncoderDTypes := {
  compute := RealFloatingDType.ofDType .Float32, mean := .Float32, meanNumeric := ⟨rfl⟩,
  variance := RealFloatingDType.ofDType .Float32, scaled := .Float32,
  scalePromotion := ⟨rfl⟩, offsetPromotion := ⟨rfl⟩ }

instance (dtypes : AutoEncoderDTypes) : DType.Numeric dtypes.mean := dtypes.meanNumeric

def AutoEncoderDTypes.ofDTypes? (compute mean variance : DType) [DType.Numeric mean] :
    Except String AutoEncoderDTypes := do
  let computeFloating ← DType.realFloating? compute
  let _ := computeFloating.down
  let varianceFloating ← DType.realFloating? variance
  let _ := varianceFloating.down
  let compute := RealFloatingDType.ofDType compute
  let variance := RealFloatingDType.ofDType variance
  match h : DType.promote? compute.val variance.val with
  | none => throw s!"Unsupported VAE variance promotion: {compute.val} * {variance.val}"
  | some scaled =>
    if h' : DType.promote? scaled mean = some compute.val then
      pure { compute, mean, meanNumeric := inferInstance, variance, scaled, scalePromotion := ⟨h⟩, offsetPromotion := ⟨h'⟩ }
    else
      throw s!"VAE statistics {variance.val}/{mean} do not preserve decoder precision {compute.val}"

end Tyr.VAE
