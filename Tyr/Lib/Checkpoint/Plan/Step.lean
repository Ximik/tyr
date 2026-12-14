import Tyr.IO.SafeTensors.Source
import Tyr.Core.FFI.Neural

/-! Steps: what one result of a plan is made of. -/

namespace Tyr.Checkpoint

/-- An input of a step: a stored tensor of an expected shape and dtype, a
stored tensor of an expected shape delivered in a dtype, or a constant the
executor makes: zeros, ones, or the identity matrix of `n` rows. -/
inductive Input where
  | stored (name : String) (spec : TensorSpec)
  | converted (name : String) (spec : TensorSpec)
  | zeros (spec : TensorSpec)
  | ones (spec : TensorSpec)
  | eye (n : Nat) (dtype : DType)

/-- What one result of a plan is made of: its inputs, and the value made of
their tensors once they are on `device`. Steps combine as an applicative, so
a step of several inputs is a function applied to their typed tensors:
`f <$> .stored "w" w <*> .zeros z`. -/
structure Step (device : Device) (α : Type) where
  private mk ::
  inputs : Array Input
  /-- The value, from the tensors of `inputs` in order; `none` if they are
  fewer than `inputs`. -/
  private run : Array RawTensor → Option α

namespace Step

variable {device : Device} {α β : Type}

/-- The stored tensor `name`, required to have shape and dtype `spec`. -/
def stored (name : String) (spec : TensorSpec) : Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.stored name spec], run := fun xs => xs[0]?.map Tensor.ofRaw! }

/-- The stored tensor `name`, required to have shape `spec.shape`, in dtype
`spec.dtype`: converted as it is read when it is stored in another dtype. -/
def converted (name : String) (spec : TensorSpec) : Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.converted name spec], run := fun xs => xs[0]?.map Tensor.ofRaw! }

/-- Zeros of shape and dtype `spec`. -/
def zeros (spec : TensorSpec) : Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.zeros spec], run := fun xs => xs[0]?.map Tensor.ofRaw! }

/-- Ones of shape and dtype `spec`. -/
def ones (spec : TensorSpec) : Step device (Tensor ⟨spec.shape, spec.dtype, device⟩) :=
  { inputs := #[.ones spec], run := fun xs => xs[0]?.map Tensor.ofRaw! }

/-- The identity matrix of `n` rows in `dtype`. -/
def eye (n : Nat) (dtype : DType) : Step device (Tensor ⟨#[n, n], dtype, device⟩) :=
  { inputs := #[.eye n dtype], run := fun xs => xs[0]?.map Tensor.ofRaw! }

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
def stacked {count : Nat} (names : Vector String count) (elem : Shape) (dtype : DType) :
    Step device (Tensor ⟨#[count] ++ elem, dtype, device⟩) :=
  if count = 0 then
    -- The stack of no tensors has no elements.
    zeros ⟨#[count] ++ elem, dtype⟩
  else
    (fun (parts : Vector (Tensor ⟨elem, dtype, device⟩) count) =>
        Tensor.ofRaw! (RawTensor.catMany! (parts.toArray.map (RawTensor.reshape! ·.raw (#[1] ++ elem))) 0))
      <$> all (names.map fun name => stored name ⟨elem, dtype⟩)

/-- `step` with its value erased to the raw tensor. -/
def eval {σ : StaticSpec} (step : Step device (Tensor σ)) (inputs : Array RawTensor) : Option RawTensor :=
  (step.run inputs).map (·.raw)

end Step

end Tyr.Checkpoint
