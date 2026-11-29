import Tyr.Core.Typed.Promotion

/-! Operator domains are independent of dtype promotion. These witnesses rule
out invalid categories; device-specific kernel availability is still checked
by the native `Except` entry points. Dynamic dtypes use the checked APIs. -/
namespace Tyr.DType

@[reducible] def reluDomain (dtype : DType) : _root_.Bool :=
  match dtype with
  | .UInt8 | .UInt16 | .UInt32 | .UInt64 | .Int8 | .Int16 | .Int32 | .Int64 => true
  | .QInt8 | .QUInt8 | .QInt32 | .QUInt4x2 | .QUInt2x4 => true
  | _ => dtype.isFloating

@[reducible] def orderedDomain (dtype : DType) : _root_.Bool :=
  match dtype with
  | .Bool => true
  | _ => dtype.reluDomain

@[reducible] def meanDomain (dtype : DType) : _root_.Bool :=
  match dtype with
  | .Complex32 | .Complex64 | .Complex128 => true
  | _ => dtype.isFloating

class Relu (dtype : DType) : Prop where
  valid : reluDomain dtype = true

class Ordered (dtype : DType) : Prop where
  valid : orderedDomain dtype = true

class Mean (dtype : DType) : Prop where
  valid : meanDomain dtype = true

instance {dtype : DType} [h : IsTrue (reluDomain dtype)] : Relu dtype := ⟨h.valid⟩
instance {dtype : DType} [h : IsTrue (orderedDomain dtype)] : Ordered dtype := ⟨h.valid⟩

/-- Validate a runtime-selected dtype before using ordering operations. -/
def ordered? (dtype : DType) : Except String (PLift (Ordered dtype)) :=
  if valid : orderedDomain dtype = true then .ok ⟨⟨valid⟩⟩
  else .error s!"Expected an ordered dtype, got {dtype}"
instance {dtype : DType} [h : IsTrue (meanDomain dtype)] : Mean dtype := ⟨h.valid⟩

instance {dtype : DType} [h : RealFloating dtype] : Relu dtype := by
  constructor
  cases dtype <;> first | rfl | cases h.valid

instance {dtype : DType} [h : RealFloating dtype] : Ordered dtype := by
  constructor
  cases dtype <;> first | rfl | cases h.valid

instance {dtype : DType} [h : RealFloating dtype] : Mean dtype := by
  constructor
  cases dtype <;> first | rfl | cases h.valid

instance {dtype : DType} [h : RealFloating dtype] : Ordered dtype.sumResult := by
  constructor
  cases dtype <;> first | rfl | cases h.valid

instance {dtype : DType} [h : FloatingOrComplex dtype] : Ordered dtype.realResult.sumResult := by
  constructor
  cases dtype <;> first | rfl | cases h.valid

end Tyr.DType
