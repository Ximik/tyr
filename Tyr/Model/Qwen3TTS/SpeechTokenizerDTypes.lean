import Tyr.Model.Qwen3TTS.DTypes
import Tyr.Core.Typed.Ops
import Tyr.Lib.Checkpoint.Plan

namespace Tyr.Qwen3TTS

/-- A codec's weights share `compute`; codebook statistics retain their stored
precisions. Their true-division result must agree with the projection input. -/
structure SpeechTokenizerDTypes where
  compute : RealFloatingDType
  usage : DType
  sum : DType
  usageNumeric : DType.Numeric usage
  sumNumeric : DType.Numeric sum
  usageOrdered : DType.Ordered usage
  usagePromotion : DType.Promotes usage usage usage
  promoted : DType
  promotion : DType.Promotes sum usage promoted
  resultEq : promoted.divideResult = compute.val

def float32SpeechTokenizerDTypes : SpeechTokenizerDTypes :=
  { compute := float32DType, usage := float32DType.val, sum := float32DType.val,
    usageNumeric := ⟨rfl⟩, sumNumeric := ⟨rfl⟩, usageOrdered := ⟨rfl⟩, usagePromotion := ⟨rfl⟩,
    promoted := .Float32, promotion := ⟨rfl⟩, resultEq := rfl }

namespace SpeechTokenizerDTypes

instance (dtypes : SpeechTokenizerDTypes) : DType.Numeric dtypes.usage := dtypes.usageNumeric
instance (dtypes : SpeechTokenizerDTypes) : DType.Numeric dtypes.sum := dtypes.sumNumeric
instance (dtypes : SpeechTokenizerDTypes) : DType.Ordered dtypes.usage := dtypes.usageOrdered
instance (dtypes : SpeechTokenizerDTypes) : DType.Promotes dtypes.usage dtypes.usage dtypes.usage := dtypes.usagePromotion

/-- Validate the relationship without converting any checkpoint tensor. -/
def ofDTypes? (compute usage sum : DType) [DType.Numeric usage] [DType.Numeric sum] : Except String SpeechTokenizerDTypes := do
  let floating ← DType.realFloating? compute
  let _ := floating.down
  let compute := RealFloatingDType.ofDType compute
  let usageOrdered : PLift (DType.Ordered usage.val) ←
    if h : usage.orderedDomain = true then pure (⟨⟨h⟩⟩ : PLift (DType.Ordered usage))
    else throw s!"Codebook usage counts require an ordered dtype, got {usage}"
  let usagePromotion : PLift (DType.Promotes usage.val usage.val usage.val) ←
    if h : DType.promote? usage usage = some usage then pure (⟨⟨h⟩⟩ : PLift (DType.Promotes usage usage usage))
    else throw s!"Codebook usage counts do not support self-promotion: {usage}"
  match h : DType.promote? sum usage with
  | none => throw s!"Unsupported codebook promotion: {sum} / {usage}"
  | some promoted =>
    if resultEq : promoted.divideResult = compute.val then
      pure { compute, usage, sum, usageNumeric := inferInstance, sumNumeric := inferInstance, usageOrdered := usageOrdered.down, usagePromotion := usagePromotion.down, promoted, promotion := ⟨h⟩, resultEq }
    else
      throw s!"Codebook division produces {promoted.divideResult}, but codec weights require {compute.val}"

/-- The precision anchors, as the checkpoint's header stores them; every other
tensor is checked against these roles by the model's plan. No tensor is read. -/
def load (src : SafeTensors.Source) (computeName usageName sumName : String) : IO SpeechTokenizerDTypes := do
  let stored (name : String) : IO SafeTensors.Stored :=
    match src.stored? name with
    | some stored => pure stored
    | none => throw <| IO.userError s!"{src.path}: no tensor '{name}'"
  let usage ← stored usageName
  let sum ← stored sumName
  match ofDTypes? (← stored computeName).dtype usage.dtype sum.dtype with
  | .ok dtypes => pure dtypes
  | .error message => throw <| IO.userError s!"Speech tokenizer codebook '{sumName}': {message}"

/-- Division keeps the backend's promoted result; the checked layout supplies
the equality needed by subsequent matrix multiplication and convolution. -/
def divideCodebook (dtypes : SpeechTokenizerDTypes) {shape : Shape} {device : Device}
    (sum : Tensor ⟨shape, dtypes.sum, device⟩)
    (usage : Tensor ⟨shape, dtypes.usage, device⟩) :
    Tensor ⟨shape, dtypes.compute.val, device⟩ :=
  letI := dtypes.promotion
  dtypes.resultEq ▸ Tensor.div sum usage

end SpeechTokenizerDTypes
end Tyr.Qwen3TTS
