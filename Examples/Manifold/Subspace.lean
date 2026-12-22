import Tyr

/-! A linear layer with a Stiefel weight learns the principal subspace of
synthetic data, is saved, and is loaded back through the checked loading rule
of manifold layers. -/

namespace Examples.Manifold.Subspace

open Tyr
open Tyr.Optim.Modular
open Tyr.Module
open Tyr.Manifolds

abbrev ambient : Nat := 16
abbrev rank : Nat := 3
abbrev samples : Nat := 512

abbrev Data := Tensor ⟨#[samples, ambient], .Float32, .CPU⟩
abbrev Layer := StiefelLinear rank ambient (hasBias := false)

/-- Points near a `rank`-dimensional subspace of the ambient space, and the
    orthonormal basis of that subspace. -/
def sample (noise : Float) : IO (Data × Stiefel ambient rank) := do
  let basis ← Stiefel.random ambient rank
  let codes ← Tensor.randn #[samples, rank]
  let jitter ← Tensor.randn #[samples, ambient]
  let data := Add.add (Tensor.mm codes (Tensor.transpose2d basis.matrix)) (Tensor.mulScalar jitter noise)
  pure (data, basis)

/-- Mean squared error of projecting `data` onto the columns of the weight. -/
def reconstructionLoss (layer : Layer) (data : Data) : Tensor ⟨#[], .Float32, .CPU⟩ :=
  let codes := Tensor.mm data layer.weight.matrix
  let residual := Sub.sub data (layer.forward2d codes)
  Tensor.meanAll (Mul.mul residual residual)

/-- Chordal distance between the subspace the layer spans and that of `basis`. -/
def subspaceError (layer : Layer) (basis : Stiefel ambient rank) : Float :=
  Grassmann.distance (Grassmann.project ambient rank layer.weight.matrix)
    (Grassmann.project ambient rank basis.matrix)

def train (layer : Layer) (data : Data) (basis : Stiefel ambient rank) (steps : Nat) : IO Layer := do
  let mut layer := layer
  for step in [0:steps] do
    let loss := reconstructionLoss layer data
    if step % 25 == 0 then
      IO.println s!"step {step}: loss {Tensor.item loss}, subspace error {subspaceError layer basis}"
    -- The gradient is an `AmbientLinear`: plain matrices, not a point.
    let gradient ← TensorStruct.grad loss layer.toAmbient (Tensor.onesLike loss)
    let lr := 0.3 * Float.pow 0.97 step.toFloat
    layer ← ManifoldLinear.applyDualMapUpdate layer gradient.weight gradient.bias lr
  pure layer

def main : IO UInt32 := do
  let tolerance := 1e-4
  let (data, basis) ← sample 0.05
  let initial : Layer ← ManifoldLinear.init (M := Stiefel) rank ambient false
  let layer ← train initial data basis 200
  let error := subspaceError layer basis
  IO.println s!"trained: loss {Tensor.item (reconstructionLoss layer data)}, subspace error {error}"
  IO.FS.withTempDir fun dir => do
    layer.save dir "subspace"
    let loaded : Layer ← ManifoldLinear.load dir tolerance "subspace"
    let difference := Tensor.frobeniusNorm (Sub.sub loaded.weight.matrix layer.weight.matrix)
    IO.println s!"saved and loaded: the weights differ by {difference}"
    -- A weight off the manifold is stored under another root and refused.
    let scaled : AmbientLinear rank ambient .CPU false :=
      { weight := Tensor.mulScalar (Tensor.detach layer.weight.matrix) 2.0, bias := When.none }
    Tyr.Checkpoint.saveParams scaled dir "scaled"
    let refused ← try
        let (_ : Layer) ← ManifoldLinear.load dir tolerance "scaled"
        pure false
      catch reason =>
        IO.println s!"a doubled weight is refused: {reason}"
        pure true
    pure (if error < 0.1 && difference == 0.0 && refused then 0 else 1)

end Examples.Manifold.Subspace

def main : IO UInt32 := Examples.Manifold.Subspace.main
