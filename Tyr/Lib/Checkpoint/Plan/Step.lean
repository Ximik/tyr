import Tyr.IO.SafeTensors.Source
import Tyr.Core.Typed.Neural

/-! Steps: what one result of a plan is made of. -/

namespace Tyr.Checkpoint

/-- An input of a step: a stored tensor of an expected shape and dtype, a
stored tensor of an expected shape delivered in a dtype, or a constant the
executor makes: zeros, ones, or the identity matrix of `n` rows. -/
inductive Input where
  | stored (name : String) (spec : TensorSpec)
  | converted (name : String) (spec : TensorSpec)
  | zeros (spec : TensorSpec) (numeric : DType.Numeric spec.dtype)
  | ones (spec : TensorSpec) (numeric : DType.Numeric spec.dtype)
  | eye (n : Nat) (dtype : DType) (numeric : DType.Numeric dtype)

/-- What one result of a plan is made of: its inputs, and the value made of
their tensors once they are on `device`. Steps combine as an applicative, so
a step of several inputs is a function applied to their typed tensors:
`f <$> .stored "w" w <*> .zeros z`. -/
structure Step (device : Device) (α : Type) where
  private mk ::
  inputs : Array Input
  /-- The value, from the tensors of `inputs` in order; `none` if they are
  fewer than `inputs`. -/
  private run : Array (Sigma Tensor) → Option α

namespace Step

variable {device : Device} {α β : Type}

/-- The stored tensor `name`, required to have shape and dtype `spec`. -/
def stored (name : String) (spec : TensorSpec) : Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.stored name spec], run := fun xs => xs[0]?.bind (Tensor.ofSome? _) }

/-- The stored tensor `name`, required to have shape `spec.shape`, in dtype
`spec.dtype`: converted as it is read when it is stored in another dtype. -/
def converted (name : String) (spec : TensorSpec) [DType.Numeric spec.dtype] :
    Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.converted name spec], run := fun xs => xs[0]?.bind (Tensor.ofSome? _) }

/-- Zeros of shape and dtype `spec`. -/
def zeros (spec : TensorSpec) [h : DType.Numeric spec.dtype] :
    Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.zeros spec h], run := fun xs => xs[0]?.bind (Tensor.ofSome? _) }

/-- Ones of shape and dtype `spec`. -/
def ones (spec : TensorSpec) [h : DType.Numeric spec.dtype] :
    Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.ones spec h], run := fun xs => xs[0]?.bind (Tensor.ofSome? _) }

/-- The identity matrix of `n` rows in `dtype`. -/
def eye (n : Nat) (dtype : DType) [h : DType.Numeric dtype] :
    Step device (Tensor ⟨#[n, n], dtype, device⟩) :=
  { inputs := #[.eye n dtype h], run := fun xs => xs[0]?.bind (Tensor.ofSome? _) }

instance : Applicative (Step device) where
  pure a := { inputs := #[], run := fun _ => some a }
  seq f x :=
    let x := x ()
    { inputs := f.inputs ++ x.inputs
      run := fun xs => f.run (xs.extract 0 f.inputs.size) <*> x.run (xs.extract f.inputs.size xs.size) }

/-- The values of `steps`, in order. -/
def all : {count : Nat} → Vector (Step device α) count → Step device (Vector α count)
  | 0, _ => pure #v[]
  | _ + 1, steps => (fun init last => init.push last) <$> all steps.pop <*> steps.back

/-- The stored tensors `names`, each of shape `elem` and dtype `dtype`,
stacked along a new first dimension. -/
def stacked {count : Nat} (names : Vector String count) (elem : Shape) (dtype : DType)
    [DType.Numeric dtype] :
    Step device (Tensor ⟨#[count] ++ elem, dtype, device⟩) :=
  if h : count = 0 then
    -- The stack of no tensors has no elements.
    zeros ⟨#[count] ++ elem, dtype⟩
  else
    haveI : NeZero count := ⟨h⟩
    Tensor.stack <$> all (names.map fun name => stored name ⟨elem, dtype⟩)

/-- `step` with its value packed with its specification. -/
def eval {σ : StaticSpec} (step : Step device (Tensor σ)) (inputs : Array (Sigma Tensor)) :
    Option (Sigma Tensor) :=
  (step.run inputs).map Tensor.toSome

end Step

end Tyr.Checkpoint
