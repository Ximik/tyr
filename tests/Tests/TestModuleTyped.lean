import LeanTest
import Tyr.Lib.Module.Linear
import Tyr.Core.TensorStruct.Derive
import Tyr.Core.Torch
open Tyr.Module

namespace Tests.ModuleTyped

open Tyr

-- Linear maps require floating or complex dtypes; integral data is cast explicitly.
example (_layer : Linear 2 3 .Int32) (_x : Tensor ⟨#[4, 2], .Int32, .CPU⟩) : True := by
  fail_if_success have _ := _layer.forward2d _x
  trivial
example (layer : Linear 2 3 .Complex64) (x : Tensor ⟨#[4, 2], .Complex64, .CPU⟩) :
    Tensor ⟨#[4, 3], .Complex64, .CPU⟩ := layer.forward2d x
example : FloatingTensorStruct (Linear 2 3 .Float64) := inferInstance

private structure MyLinear (inDim outDim : Nat) where
  weight : Tensor { shape := #[outDim, inDim], dtype := .Float32, device := .CPU }
  bias : Option (Tensor { shape := #[outDim], dtype := .Float32, device := .CPU }) := none
  deriving TensorStruct

private instance {inDim outDim batch : Nat} :
    Module (MyLinear inDim outDim) (Tensor { shape := #[batch, inDim], dtype := .Float32, device := .CPU })
      (Tensor { shape := #[batch, outDim], dtype := .Float32, device := .CPU }) where
  forward m x :=
    let y := Tensor.linear x m.weight
    match m.bias with
    | some b => Add.add y (Tensor.broadcastTo b #[batch, outDim])
    | none => y

@[test]
def testPureModuleForward : IO Unit := do
  let lin : MyLinear 3 2 := ⟨Tensor.ones #[2, 3], some (Tensor.ones #[2])⟩
  let input := Tensor.ones #[4, 3]
  let pureOutput : Tensor { shape := #[4, 2], dtype := .Float32, device := .CPU } := Module.forward lin input
  LeanTest.assertEqual (Tensor.item (Tensor.sumAll pureOutput)) 32.0
    "Each output is the sum of three unit products plus a unit bias"

private def checkUniformLike (dtype : DType) [DType.RealFloating dtype] : IO Unit := do
  let support ← dtype.acquireConstantSupport .CPU
  let _ := support.down
  let reference : Tensor ⟨#[2, 3], dtype, .CPU⟩ := Tensor.zerosFor _
  let sample ← Tensor.uniformLike reference (← IO.ofExcept (Interval.ofBounds? (-0.25) 0.5))
  let values := sample.raw.getValues
  for i in [:values.size] do
    LeanTest.assertTrue (values[i]!.isFinite && values[i]! >= -0.25 && values[i]! <= 0.5)
      s!"Uniform sample must retain valid {dtype} values and range"

example (_x : Tensor ⟨#[2, 3], .Int64, .CPU⟩) : True := by
  fail_if_success have _ := Tensor.uniformLike _x
  trivial

@[test]
def testUniformLikeDTypeAndBounds : IO Unit := do
  checkUniformLike .Float16
  checkUniformLike .BFloat16
  checkUniformLike .Float32
  checkUniformLike .Float64
  LeanTest.assertTrue (!(Interval.ofBounds? 1.0 (-1.0)).toBool)
    "Reversed bounds are not an interval"
  LeanTest.assertTrue (!(Interval.ofBounds? 0.0 (1.0 / 0.0)).toBool)
    "An infinite bound is not an interval"
  LeanTest.assertTrue (!(Interval.ofBounds? (0.0 / 0.0) 1.0).toBool)
    "A NaN bound is not an interval"

end Tests.ModuleTyped
