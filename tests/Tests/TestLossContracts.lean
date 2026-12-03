import LeanTest
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices

open Tyr

namespace Tests.LossContracts

private def checkCrossEntropy (dtype : DType) [DType.RealFloating dtype] : IO Unit := do
  let input := (Tensor.zeros #[2, 2]).castDType dtype
  let targets := Indices.ofFn (n := 2) fun i : Fin 2 => i
  let mean := Tensor.crossEntropy input targets
  let losses := Tensor.crossEntropyNone input targets
  LeanTest.assertEqual mean.raw.dtype dtype
  LeanTest.assertEqual losses.raw.dtype dtype
  LeanTest.assertTrue (Float.abs (mean.item - Float.log 2) < 1e-6)
  let values := losses.toFloatArray
  LeanTest.assertEqual values.size 2
  for value in values do
    LeanTest.assertTrue (Float.abs (value - Float.log 2) < 1e-6)

@[test] def testCrossEntropyFloatingDTypes : IO Unit := do
  checkCrossEntropy .Float32
  checkCrossEntropy .Float64

end Tests.LossContracts
