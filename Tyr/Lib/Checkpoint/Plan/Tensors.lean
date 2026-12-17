import Tyr.Lib.Checkpoint.Plan.Basic
import Tyr.Core.Typed.Neural

/-! Declarations of one tensor: stored, converted, constant or stacked. -/

namespace Tyr.Checkpoint.PlanM

variable {device : Device}

/-- The stored tensor `name`, required to have shape and dtype `spec`. -/
def tensor (name : String) (spec : TensorSpec) :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  step (.stored name spec)

/-- The first of `names` the checkpoint has, missing if none is, in dtype
`spec.dtype`: converted as it is read when it is stored in another dtype. -/
def tensorOf (names : Array String) (spec : TensorSpec) [DType.Numeric spec.dtype] :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) := do
  let some name ← firstPresent? names | abort (.missing names)
  step (.converted name spec)

/-- `tensorOf`, `none` if the checkpoint has none of `names`. -/
def tensorOf? (names : Array String) (spec : TensorSpec) [DType.Numeric spec.dtype] :
    PlanM device (Option (Build (Tensor ⟨spec.shape, spec.dtype, device⟩))) := do
  if (← firstPresent? names).isNone then return none
  return some (← tensorOf names spec)

/-- Zeros of shape and dtype `spec`, read from no stored tensor. -/
def zeros (spec : TensorSpec) [DType.Numeric spec.dtype] : PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  step (.zeros spec)

/-- Ones of shape and dtype `spec`, read from no stored tensor. -/
def ones (spec : TensorSpec) [DType.Numeric spec.dtype] : PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  step (.ones spec)

/-- The identity matrix of `n` rows in `dtype`, read from no stored tensor. -/
def eye (n : Nat) (dtype : DType) [DType.Numeric dtype] : PlanM device (Build (Tensor ⟨#[n, n], dtype, device⟩)) :=
  step (.eye n dtype)

/-- The first of `names` the checkpoint has, with shape `shape` and the dtype
it is stored in. -/
def tensorAnyOf (names : Array String) (shape : Shape) :
    PlanM device (Build (Σ dtype : NumericDType, Tensor ⟨shape, dtype.val, device⟩)) := do
  let some (name, stored) ← firstStored? names | abort (.missing names)
  let t ← tensor name ⟨shape, stored.dtype⟩
  return return ⟨⟨stored.dtype, stored.numeric.valid⟩, ← t⟩

/-- `tensorAnyOf`, `none` if the checkpoint has none of `names`. -/
def tensorAnyOf? (names : Array String) (shape : Shape) :
    PlanM device (Option (Build (Σ dtype : NumericDType, Tensor ⟨shape, dtype.val, device⟩))) := do
  if (← firstPresent? names).isNone then return none
  return some (← tensorAnyOf names shape)

/-- The stored tensors `names`, each of shape `elem` and dtype `dtype`,
stacked along a new first dimension. -/
def stack {count : Nat} (names : Vector String count) (elem : Shape) (dtype : DType)
    [DType.Numeric dtype] :
    PlanM device (Build (Tensor ⟨#[count] ++ elem, dtype, device⟩)) :=
  step (.stacked names elem dtype)

end Tyr.Checkpoint.PlanM
