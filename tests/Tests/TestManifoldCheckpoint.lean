import LeanTest
import Tests.Assertions
import Tyr.Lib.Checkpoint.Manifold

namespace Tests.ManifoldCheckpoint

open LeanTest
open Tyr
open Tyr.Optim.Modular

-- The loader of tensor trees does not accept a layer that holds a manifold point.
example (_layer : StiefelLinear 4 6) (_dir : System.FilePath) : True := by
  fail_if_success
    have _ := Tyr.Checkpoint.loadParams _layer _dir
  trivial

@[test]
def testStiefelLinearRoundTrip : IO Unit := IO.FS.withTempDir fun dir => do
  let layer : StiefelLinear 4 6 ← ManifoldLinear.init (M := Tyr.Manifolds.Stiefel) 4 6 true
  layer.save dir
  let loaded : StiefelLinear 4 6 ← ManifoldLinear.load dir 1e-4
  LeanTest.assertEqual loaded.weight.matrix.toFloatArray layer.weight.matrix.toFloatArray
    "A loaded weight is the stored one, not a projection of it"
  LeanTest.assertTrue (Tensor.requiresGrad loaded.weight.matrix && Tensor.isLeaf loaded.weight.matrix)
    "A loaded weight is an autograd leaf"
  match loaded.bias.toOption, layer.bias.toOption with
  | some loadedBias, some bias => LeanTest.assertEqual loadedBias.toFloatArray bias.toFloatArray
  | _, _ => throw <| IO.userError "a layer with a bias has one"

@[test]
def testStiefelLinearRefusesMatrixOffTheManifold : IO Unit := IO.FS.withTempDir fun dir => do
  let layer : StiefelLinear 4 6 (hasBias := false) ←
    ManifoldLinear.init (M := Tyr.Manifolds.Stiefel) 4 6 false
  let scaled : AmbientLinear 4 6 .CPU false :=
    { weight := Tensor.mulScalar (Tensor.detach layer.weight.matrix) 1.01, bias := When.none }
  Tyr.Checkpoint.saveParams scaled dir
  Tests.assertThrows
    (do let (_ : StiefelLinear 4 6 (hasBias := false)) ← ManifoldLinear.load dir 1e-4)
    "'param.weight': the columns are not orthonormal"
  -- The tolerance is the caller's: a looser one admits the same file.
  let (_ : StiefelLinear 4 6 (hasBias := false)) ← ManifoldLinear.load dir 0.1

@[test]
def testOrthogonalLinearRoundTrip : IO Unit := IO.FS.withTempDir fun dir => do
  let layer : OrthogonalLinear 5 ← ManifoldLinear.init (M := OrthogonalMatrix) 5 5 true
  layer.save dir "rotation"
  let loaded : OrthogonalLinear 5 ← ManifoldLinear.load dir 1e-4 "rotation"
  LeanTest.assertEqual loaded.weight.matrix.toFloatArray layer.weight.matrix.toFloatArray

@[test]
def testHyperbolicVectorRoundTripAndRefusal : IO Unit := IO.FS.withTempDir fun dir => do
  let point : HyperbolicVector 5 ← ManifoldVectorParam.init (V := Tyr.Manifolds.Hyperbolic) 5
  point.save dir
  let loaded : HyperbolicVector 5 ← ManifoldVectorParam.load dir 1e-4
  LeanTest.assertEqual loaded.value.coords.toFloatArray point.value.coords.toFloatArray
  -- The mirror image satisfies ⟨x,x⟩_L = -1 on the other sheet.
  let mirrored := Tensor.mulScalar (Tensor.detach point.value.coords) (-1.0)
  Tyr.Checkpoint.saveParams mirrored dir "mirrored"
  Tests.assertThrows
    (do let (_ : HyperbolicVector 5) ← ManifoldVectorParam.load dir 1e-4 "mirrored")
    "not on the future sheet"

end Tests.ManifoldCheckpoint
