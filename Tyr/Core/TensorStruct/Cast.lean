import Tyr.Core.TensorStruct

/-!
# Type-directed tensor-tree conversion

`TensorStruct.castTo Target source` uses the destination Lean type as a tree of
tensor specifications. Each leaf can request a different dtype and placement;
no destination tensor template is allocated. Shapes and container structure are
preserved: a leaf converts only to a leaf of its own shape. Static fields
retain their values.
-/

namespace Tyr

/-- Convert a tensor tree to a possibly different type. Instances preserve its
structure, and a tensor leaf has an instance only for a destination of its own
shape. There is deliberately no catch-all identity instance: tensor-containing
records must traverse their fields even when their source and destination types
agree. -/
class TensorTreeCast (α β : Type) where
  cast : α → β

namespace TensorTreeCast

instance {s : Shape} {d d' : DType} {dev dev' : Device} :
    TensorTreeCast (Tensor ⟨s, d, dev⟩) (Tensor ⟨s, d', dev'⟩) where
  cast tensor := tensor.convert d' dev'

/-- Preserve the hidden dtype while converting placement. An existential
destination does not request a dtype conversion. -/
instance {shape : Shape} {device targetDevice : Device} :
    TensorTreeCast (SomeDTypeTensor shape device) (SomeDTypeTensor shape targetDevice) where
  cast source := ⟨source.1, source.2.convert source.1 targetDevice⟩

instance {shape : Shape} {device targetDevice : Device} {dtype : DType} :
    TensorTreeCast (SomeDTypeTensor shape device) (Tensor ⟨shape, dtype, targetDevice⟩) where
  cast source := source.2.convert dtype targetDevice

instance {shape : Shape} {dtype : DType} {device targetDevice : Device} :
    TensorTreeCast (Tensor ⟨shape, dtype, device⟩) (SomeDTypeTensor shape targetDevice) where
  cast source := ⟨dtype, source.convert dtype targetDevice⟩

instance {s : Shape} {d d' : DType} {dev dev' : Device} :
    TensorTreeCast (Frozen ⟨s, d, dev⟩) (Frozen ⟨s, d', dev'⟩) where
  cast source := { tensor := source.tensor.convert d' dev' }

instance {α : Type} : TensorTreeCast (Static α) (Static α) where cast source := source

instance {sourceDType targetDType : DType} {sourceDevice targetDevice : Device} :
    TensorTreeCast (ShapePackedTensor sourceDType sourceDevice)
      (ShapePackedTensor targetDType targetDevice) where
  cast source := ⟨source.1, source.2.convert targetDType targetDevice⟩

instance [TensorTreeCast α α'] [TensorTreeCast β β'] :
    TensorTreeCast (α × β) (α' × β') where
  cast source := (cast source.1, cast source.2)

instance [TensorTreeCast α β] : TensorTreeCast (Array α) (Array β) where
  cast source := source.map cast

instance [TensorTreeCast α β] : TensorTreeCast (List α) (List β) where
  cast source := source.map cast

instance [TensorTreeCast α β] : TensorTreeCast (Option α) (Option β) where
  cast source := source.map cast

instance {n : Nat} [TensorTreeCast α β] :
    TensorTreeCast (Vector α n) (Vector β n) where
  cast source := source.map cast

-- Explicit scalar identities keep metadata while avoiding an instance that
-- could silently skip tensor fields in an arbitrary same-typed record.
instance : TensorTreeCast Unit Unit where cast source := source
instance : TensorTreeCast Bool Bool where cast source := source
instance : TensorTreeCast Nat Nat where cast source := source
instance : TensorTreeCast Int Int where cast source := source
instance : TensorTreeCast Float Float where cast source := source
instance : TensorTreeCast String String where cast source := source
instance : TensorTreeCast Char Char where cast source := source
instance : TensorTreeCast UInt8 UInt8 where cast source := source
instance : TensorTreeCast UInt16 UInt16 where cast source := source
instance : TensorTreeCast UInt32 UInt32 where cast source := source
instance : TensorTreeCast UInt64 UInt64 where cast source := source
instance : TensorTreeCast USize USize where cast source := source
instance : TensorTreeCast Int8 Int8 where cast source := source
instance : TensorTreeCast Int16 Int16 where cast source := source
instance : TensorTreeCast Int32 Int32 where cast source := source
instance : TensorTreeCast Int64 Int64 where cast source := source
instance : TensorTreeCast ISize ISize where cast source := source
instance {n : Nat} : TensorTreeCast (Fin n) (Fin n) where cast source := source
instance : TensorTreeCast DType DType where cast source := source
instance : TensorTreeCast Device Device where cast source := source
instance : TensorTreeCast StaticSpec StaticSpec where cast source := source

end TensorTreeCast

namespace TensorStruct

/-- Convert to the destination tree of tensor types, with no allocated target
template. Each target leaf has an exact dtype and device; a leaf whose target
differs is converted natively, and a conversion the backend does not implement
aborts. -/
def castTo (β : Type) {α : Type} [TensorTreeCast α β] (source : α) : β :=
  TensorTreeCast.cast source

end TensorStruct

end Tyr
