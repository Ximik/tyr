import Tyr.Core.FFI.Basic.Types

namespace Tyr.DType

/-- Dtypes whose element is one plain number, read without other data:
excludes quantized dtypes (a value needs a scale), opaque bits containers,
sub-byte shells, packed Float4 and the exponent-only `Float8E8M0FNU`, which
has no zero. -/
@[reducible] def isNumeric : DType → _root_.Bool
  | .UInt8 | .Int8 | .Int16 | .Int32 | .Int64 | .UInt16 | .UInt32 | .UInt64
  | .Float16 | .BFloat16 | .Float32 | .Float64 | .Bool
  | .Float8E4M3FN | .Float8E5M2 | .Float8E4M3FNUZ | .Float8E5M2FNUZ
  | .Complex32 | .Complex64 | .Complex128 => true
  | _ => false

/-- Erased evidence that a dtype's element is one plain number: it has exact
zero and one, and its values convert to and from other such dtypes. -/
class Numeric (dtype : DType) : Prop where
  valid : dtype.isNumeric = true

instance : Numeric .UInt8 := ⟨rfl⟩
instance : Numeric .Int8 := ⟨rfl⟩
instance : Numeric .Int16 := ⟨rfl⟩
instance : Numeric .Int32 := ⟨rfl⟩
instance : Numeric .Int64 := ⟨rfl⟩
instance : Numeric .UInt16 := ⟨rfl⟩
instance : Numeric .UInt32 := ⟨rfl⟩
instance : Numeric .UInt64 := ⟨rfl⟩
instance : Numeric .Float16 := ⟨rfl⟩
instance : Numeric .BFloat16 := ⟨rfl⟩
instance : Numeric .Float32 := ⟨rfl⟩
instance : Numeric .Float64 := ⟨rfl⟩
instance : Numeric .Bool := ⟨rfl⟩
instance : Numeric .Float8E4M3FN := ⟨rfl⟩
instance : Numeric .Float8E5M2 := ⟨rfl⟩
instance : Numeric .Float8E4M3FNUZ := ⟨rfl⟩
instance : Numeric .Float8E5M2FNUZ := ⟨rfl⟩
instance : Numeric .Complex32 := ⟨rfl⟩
instance : Numeric .Complex64 := ⟨rfl⟩
instance : Numeric .Complex128 := ⟨rfl⟩

/-- Every dtype SafeTensors stores is numeric. -/
theorem numeric_of_safeTensorFormat {dtype : DType} (h : dtype.safeTensorFormat?.isSome = true) :
    Numeric dtype :=
  ⟨by cases dtype <;> simp_all [safeTensorFormat?, isNumeric]⟩

/-- Validate a runtime-selected dtype before using it where `Numeric` is required. -/
def numeric? (dtype : DType) : Except String (PLift (Numeric dtype)) :=
  if valid : dtype.isNumeric = true then .ok ⟨⟨valid⟩⟩
  else .error s!"{dtype} is not a numeric dtype"

end Tyr.DType
