import LeanTest
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices

namespace Tests.OperationContracts

open Tyr

private def expectError {α : Type} (result : Except String α) (fragment : String) : IO Unit :=
  match result with
  | .ok _ => LeanTest.fail s!"Expected rejection containing {fragment}"
  | .error message => LeanTest.assertTrue (message.containsSubstr fragment) message

-- Domain and axis requirements, one block per operation family.
example (_values : Tensor ⟨#[2], .Float32, .CPU⟩) (_complex : Tensor ⟨#[2], .Complex64, .CPU⟩) : True := by
  have _ := Tensor.relu _values
  fail_if_success have _ := Tensor.relu _complex
  trivial

example (_values : Tensor ⟨#[2], .Float32, .CPU⟩) : True := by
  have _ := Tensor.sumDim _values 0
  fail_if_success have _ := Tensor.sumDim _values 1
  trivial

example (_values : Tensor ⟨#[2], .Float32, .CPU⟩) (_ints : Tensor ⟨#[2], .Int64, .CPU⟩) : True := by
  have _ := Tensor.meanAll _values
  fail_if_success have _ := Tensor.meanAll _ints
  have _ := Tensor.meanDim _values 0
  fail_if_success have _ := Tensor.meanDim _values 1
  fail_if_success have _ := Tensor.meanDim _ints 0
  trivial

example (x : Tensor ⟨#[2], .Int64, .CPU⟩) (y : Tensor ⟨#[2], .Float32, .CPU⟩)
    (condition : Tensor ⟨#[2], .Bool, .CPU⟩) : Tensor ⟨#[2], .Float32, .CPU⟩ :=
  Tensor.whereSelect condition x y


-- Sizes the operation has no meaning for.
example (_q : Tensor ⟨#[1, 2, 3, 4], .Float32, .CPU⟩) (_q0 : Tensor ⟨#[1, 0, 3, 4], .Float32, .CPU⟩) : True := by
  have _ := Tensor.attention _q _q _q
  fail_if_success have _ := Tensor.attention _q0 _q0 _q0
  fail_if_success have _ := Tensor.attentionGQA (kvHeads := 0) _q0 _q0 _q0
  trivial

example (_x : Tensor ⟨#[1, 2, 5], .Float32, .CPU⟩) (_w : Tensor ⟨#[3, 2, 2], .Float32, .CPU⟩)
    (_w0 : Tensor ⟨#[0, 2, 2], .Float32, .CPU⟩) (_x0 : Tensor ⟨#[1, 2, 0], .Float32, .CPU⟩) : True := by
  have _ := Tensor.conv1d _x _w
  fail_if_success have _ := Tensor.conv1d _x _w0
  fail_if_success have _ := Tensor.conv1d _x0 _w 1 1
  trivial

example : True := by
  have _ := Tensor.arangeFrom 3 5
  fail_if_success have _ := Tensor.arangeFrom 5 3
  trivial

example (_m : Tensor ⟨#[2, 2], .Float32, .CPU⟩) (_m0 : Tensor ⟨#[0, 0], .Float32, .CPU⟩) : True := by
  have _ := Tensor.matrixLog? _m
  fail_if_success have _ := Tensor.matrixLog? _m0
  have _ := Tensor.qrReduced _m
  fail_if_success have _ := Tensor.qrReduced _m0
  trivial

example (_logits : Tensor ⟨#[2], .Float32, .CPU⟩) (_scalar : Tensor ⟨#[], .Float32, .CPU⟩) : True := by
  have _ := Tensor.topKFilter _logits 1
  fail_if_success have _ := Tensor.topKFilter _scalar 1
  have _ := Tensor.topPFilter _logits (Probability.ofRatio 9 10)
  fail_if_success have _ := Tensor.topPFilter _scalar (Probability.ofRatio 9 10)
  trivial

-- Dtypes the operation has no meaning for.
example (_values : Tensor ⟨#[2], .Float32, .CPU⟩) (_ints : Tensor ⟨#[2], .Int64, .CPU⟩)
    (_bools : Tensor ⟨#[2], .Bool, .CPU⟩) (_mask : Tensor ⟨#[2], .Bool, .CPU⟩) : True := by
  have _ := Tensor.allclose _values _values
  fail_if_success have _ := Tensor.allclose _ints _ints
  fail_if_success have _ := Tensor.allclose _bools _bools
  have _ := Tensor.maskedFill _values _mask 1.0
  fail_if_success have _ := Tensor.maskedFill _ints _mask 1.0
  have _ := Tensor.abs _ints
  fail_if_success have _ := Tensor.abs _bools
  have _ := Tensor.topKFilter _values 1
  fail_if_success have _ := Tensor.topKFilter _ints 1
  trivial

example (_values : Tensor ⟨#[2, 3], .Float32, .CPU⟩) (_bools : Tensor ⟨#[2, 3], .Bool, .CPU⟩) : True := by
  have _ := Tensor.argmax _values 1
  fail_if_success have _ := Tensor.argmax _bools 1
  have _ := Tensor.topKLast2d _values 2
  fail_if_success have _ := Tensor.topKLast2d _bools 2
  trivial

example (_int : Tensor ⟨#[], .Int64, .CPU⟩) (_float : Tensor ⟨#[], .Float32, .CPU⟩)
    (_complex : Tensor ⟨#[2], .Complex64, .CPU⟩) (_values : Tensor ⟨#[2], .Float32, .CPU⟩) : True := by
  have _ := Tensor.itemInt _int
  fail_if_success have _ := Tensor.itemInt _float
  have _ := Tensor.ltScalar _values 0.5
  fail_if_success have _ := Tensor.ltScalar _complex 0.5
  trivial

example (_ints : Tensor ⟨#[2, 2], .Int64, .CPU⟩) (_m : Tensor ⟨#[2, 2], .Float32, .CPU⟩)
    (_x : Tensor ⟨#[1, 1, 2], .Float32, .CPU⟩) (_xi : Tensor ⟨#[1, 1, 2], .Int64, .CPU⟩)
    (_w : Tensor ⟨#[2], .Float32, .CPU⟩) (_wi : Tensor ⟨#[2], .Int64, .CPU⟩) : True := by
  have _ := Tensor.matrixExp _m
  fail_if_success have _ := Tensor.matrixExp _ints
  have _ := Tensor.qrComplete _m
  fail_if_success have _ := Tensor.qrComplete _ints
  have _ := Tensor.layerNorm _x _w _w
  fail_if_success have _ := Tensor.layerNorm _xi _wi _wi
  trivial

example (_x : Tensor ⟨#[2, 3], .Float32, .CPU⟩) (_w : Tensor ⟨#[3], .Float32, .CPU⟩)
    (_wrong : Tensor ⟨#[5], .Float32, .CPU⟩) : True := by
  have _ := Tensor.rmsNormPreserving _x _w
  fail_if_success have _ := Tensor.rmsNormPreserving _x _wrong
  trivial

@[test] def testWherePromotesOperands : IO Unit := do
  let x := (Tensor.fromInt64Array #[1, 2])
  let y := (Tensor.fromFloatArray #[9.5, 8.5])
  let condition := Tensor.eqScalar (Tensor.fromInt64Array #[0, 0]) 1
  let result : Tensor ⟨#[2], .Float32, .CPU⟩ := Tensor.whereSelect condition x y
  LeanTest.assertEqual result.raw.dtype .Float32
  LeanTest.assertEqual (result.toFloatArray) #[9.5, 8.5]

example (_empty : Tensor ⟨#[0], .Float32, .CPU⟩) (_complex : Tensor ⟨#[2], .Complex64, .CPU⟩)
    (_values : Tensor ⟨#[2], .Float32, .CPU⟩) : True := by
  have _ := Tensor.maxAll _values
  fail_if_success have _ := Tensor.maxAll _empty
  fail_if_success have _ := Tensor.maxAll _complex
  trivial

@[test] def testShapeErrorsAreRecoverable : IO Unit := do
  let x := Tensor.ones #[2]
  expectError (Tensor.catMany? #[x.packShape, x.packShape] 9 #[4]) "axis"
  expectError (Tensor.catMany? (d := .Float32) (dev := .CPU) #[] 0 #[0]) "at least one"
  expectError (Tensor.catMany? #[x.packShape, x.packShape] 0 #[5]) "Expected shape"
  let concatenated ← IO.ofExcept (Tensor.catMany? #[x.packShape, x.packShape] 0 #[4])
  LeanTest.assertEqual (concatenated.toFloatArray) #[1, 1, 1, 1]
  let summed := Tensor.sumDim x 0
  LeanTest.assertEqual (summed.toFloatArray) #[2]

@[test] def testOperatorDomains : IO Unit := do
  let complex := (Tensor.fromFloatArray #[2, 4]).castDType .Complex64
  let mean := Tensor.meanAll complex
  LeanTest.assertEqual mean.raw.dtype .Complex64
  LeanTest.assertEqual (mean.toFloat32.toFloatArray) #[3]
  let maximum := Tensor.maxAll (Tensor.fromInt64Array #[2, 4])
  LeanTest.assertEqual maximum.itemInt 4

example (_left : Tensor ⟨#[2, 2], .BFloat16, .CPU⟩)
    (_right : Tensor ⟨#[2, 2], .Float32, .CPU⟩)
    (_input : Tensor ⟨#[1, 2, 2], .Float32, .CPU⟩)
    (_bias : Tensor ⟨#[2], .Float32, .CPU⟩)
    (_otherBias : Tensor ⟨#[2], .Float64, .CPU⟩) : True := by
  have _ := Tensor.mm _right _right
  fail_if_success have _ := Tensor.mm _left _right
  fail_if_success have _ := Tensor.linear _left _right
  have _ := Tensor.affine3d _input _right _bias
  fail_if_success have _ := Tensor.affine3d _input _left _bias
  fail_if_success have _ := Tensor.affine3d _input _right _otherBias
  trivial

@[test] def testMatrixActualDTypeEquality : IO Unit := do
  let left := (Tensor.ones #[2, 2]).toBFloat16
  let product := Tensor.mm left left
  LeanTest.assertEqual product.raw.dtype .BFloat16
  LeanTest.assertEqual (product.toFloatArray) #[2, 2, 2, 2]

@[test] def testAffineActualDTypeEquality : IO Unit := do
  let input := (Tensor.full #[1, 2, 2] 3)
  let weight := (Tensor.full #[2, 2] 2)
  let bias := (Tensor.ones #[2])
  let result := Tensor.affine3d input weight bias
  LeanTest.assertEqual result.raw.dtype .Float32
  LeanTest.assertEqual (result.toFloatArray) #[13, 13, 13, 13]

example (_values : Tensor ⟨#[2, 2], .Float32, .CPU⟩) (_ints : Tensor ⟨#[2, 2], .Int64, .CPU⟩)
    (_empty : Tensor ⟨#[0, 2], .Float32, .CPU⟩) : True := by
  have _ := Tensor.spectralNorm? _values
  fail_if_success have _ := Tensor.spectralNorm? _ints
  fail_if_success have _ := Tensor.spectralNorm? _empty
  have _ := Tensor.nuclearNorm? _values
  fail_if_success have _ := Tensor.nuclearNorm? _ints
  have _ := Tensor.nuclearNorm? _empty
  trivial

example {d : DType} [DType.FloatingOrComplex d]
    (input : Tensor ⟨#[2, 2], d, .CPU⟩) : Except String Float := do
  pure ((← Tensor.spectralNorm? input) + (← Tensor.nuclearNorm? input))

private def checkSingularValueNorms (dtype : DType) [DType.FloatingOrComplex dtype] : IO Unit := do
  let input := ((Tensor.fromFloatArray #[3, 0, 0, 4]).reshape #[2, 2]).castDType dtype
  LeanTest.assertEqual (← IO.ofExcept (Tensor.spectralNorm? input)) 4
  LeanTest.assertEqual (← IO.ofExcept (Tensor.nuclearNorm? input)) 7

@[test] def testSingularValueNormDomains : IO Unit := do
  checkSingularValueNorms .Float32
  checkSingularValueNorms .Float64
  checkSingularValueNorms .Complex64
  checkSingularValueNorms .Complex128
  LeanTest.assertEqual (← IO.ofExcept (Tensor.nuclearNorm? (Tensor.zeros #[0, 2]))) 0

@[test] def testSingularInverseIsAnError : IO Unit := do
  LeanTest.assertTrue (Tensor.inv? (Tensor.zeros #[2, 2])).toOption.isNone
  let inverse ← IO.ofExcept (Tensor.inv? ((Tensor.fromFloatArray #[2, 0, 0, 4]).reshape #[2, 2]))
  LeanTest.assertEqual (inverse.toFloatArray) #[0.5, 0, 0, 0.25]

end Tests.OperationContracts
