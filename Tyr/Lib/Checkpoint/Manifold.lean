import Tyr.Lib.Optim.Modular.Manifold
import Tyr.Lib.Checkpoint.Plan
import Tyr.Lib.Checkpoint.Snapshot

/-! Saving and loading manifold-native layers.

A layer is saved as its plain tensors. Loading admits a stored matrix as a
manifold point only if it is on the manifold within a tolerance the caller
states, and leaves its values unchanged. -/

namespace Tyr.Optim.Modular

open Tyr
open Tyr.Checkpoint

variable {device : Device}

namespace ManifoldLinear

variable {M : Nat → Nat → Type} [MatrixManifoldCarrier M device] {in_dim out_dim : Nat} {hasBias : Bool}

/-- The layer stored as `<root>.weight` and, with a bias, `<root>.bias.ofTrue`:
    the names the tensor-tree traversal gives the leaves of its `AmbientLinear`.
    The weight is admitted if it is on the manifold within `tolerance`. -/
def plan (root : String) (tolerance : Float)
    (h : MatrixManifoldCarrier.ShapeOK M out_dim in_dim := by decide) :
    PlanM device (Build (ManifoldLinear (device := device) M in_dim out_dim hasBias)) := do
  let weight ← PlanM.admitted (.stored s!"{root}.weight" ⟨#[out_dim, in_dim], .Float32⟩)
    (MatrixManifoldCarrier.ofMatrix? (device := device) (M := M) h · tolerance)
  let bias ← PlanM.select hasBias (pure (pure ())) (PlanM.tensor s!"{root}.bias.ofTrue" ⟨#[out_dim], .Float32⟩)
  return return { weight := ← weight, bias := ← bias }

/-- Save the layer to `<dir>/<root>.safetensors`. -/
def save (lin : ManifoldLinear (device := device) M in_dim out_dim hasBias)
    (dir : System.FilePath) (root : String := "param") : IO Unit :=
  saveParams lin.toAmbient dir root

/-- Load what `save` saved, with its tensors as autograd leaves. Fails if the
    stored weight is not on the manifold within `tolerance`. -/
def load (dir : System.FilePath) (tolerance : Float) (root : String := "param")
    (h : MatrixManifoldCarrier.ShapeOK M out_dim in_dim := by decide) :
    IO (ManifoldLinear (device := device) M in_dim out_dim hasBias) := do
  let src ← SafeTensors.Source.open (dir / s!"{root}.safetensors")
  let lin : ManifoldLinear (device := device) M in_dim out_dim hasBias ←
    execute src device (plan root tolerance h)
  let weight ← MatrixManifoldCarrier.parameter (device := device) lin.weight
  let bias ← When.mapM Tensor.parameter lin.bias
  pure { weight, bias }

end ManifoldLinear

namespace ManifoldVectorParam

variable {V : Nat → Type} [VectorManifoldCarrier V device] {n : Nat}

/-- The parameter stored as `name`, admitted if it is on the manifold within
    `tolerance`. -/
def plan (name : String) (tolerance : Float) :
    PlanM device (Build (ManifoldVectorParam (device := device) V n)) := do
  let value ← PlanM.admitted
    (.stored name ⟨#[VectorManifoldCarrier.ambientDim (device := device) (V := V) n], .Float32⟩)
    (VectorManifoldCarrier.ofVector? (device := device) (V := V) n · tolerance)
  return return { value := ← value }

/-- Save the parameter to `<dir>/<name>.safetensors`. -/
def save (p : ManifoldVectorParam (device := device) V n)
    (dir : System.FilePath) (name : String := "param") : IO Unit :=
  saveParams (VectorManifoldCarrier.toVector (device := device) p.value) dir name

/-- Load what `save` saved, with its coordinates as an autograd leaf. Fails if
    they are not on the manifold within `tolerance`. -/
def load (dir : System.FilePath) (tolerance : Float) (name : String := "param") :
    IO (ManifoldVectorParam (device := device) V n) := do
  let src ← SafeTensors.Source.open (dir / s!"{name}.safetensors")
  let p : ManifoldVectorParam (device := device) V n ← execute src device (plan name tolerance)
  pure { value := ← VectorManifoldCarrier.parameter (device := device) p.value }

end ManifoldVectorParam

end Tyr.Optim.Modular
