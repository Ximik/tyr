import Tyr.Core.FFI.RawTensor

/-! Native SafeTensors byte transfer. Headers are parsed and written in Lean
(`Tyr.IO.SafeTensors.File`); native code only moves tensor data. -/

namespace Tyr.SafeTensors

/-- Where a tensor is stored: a file, and the absolute byte range of its data
in that file. -/
structure Stored where
  file : System.FilePath
  dtype : DType
  numeric : DType.Numeric dtype
  shape : Shape
  offset : Nat
  length : Nat
  deriving Repr

instance (stored : Stored) : DType.Numeric stored.dtype := stored.numeric

/-- A read of a stored tensor: delivered in `dtype`, converted from the dtype
it is stored in when the two differ. -/
structure Read where
  stored : Stored
  dtype : DType
  deriving Repr

/-- `stored`, delivered in the dtype it is stored in. -/
def Read.exact (stored : Stored) : Read := { stored, dtype := stored.dtype }

end Tyr.SafeTensors

namespace Tyr.RawTensor

/-- The tensors `reads` name, in order, on `device`, each in its read's dtype.
A tensor read in another dtype than it is stored in is a new tensor, converted
from the stored bytes: on the CPU directly from the file, elsewhere on the
device after the transfer. Of the rest, on the CPU a tensor whose
bytes start at a 64-byte boundary, the alignment of every tensor libtorch
allocates, is a view of a private mapping of its file. Any other tensor is copied. A
value update never writes into a view: it copies its destination first, as it
does for every tensor whose storage libtorch did not allocate. A file must not
change while a view of it lives. Fails unless
every length is its tensor's byte size and lies inside its file. -/
@[extern "lean_tyr_safetensors_load"]
opaque safeTensorsLoad (reads : @& Array SafeTensors.Read) (device : @& Device) :
    IO (Array RawTensor)

/-- Write a SafeTensors file: the header's byte size, the header, then each
tensor's contiguous CPU bytes in order. Aborts unless each tensor's byte size
is its entry in `lengths`. -/
@[extern "lean_torch_safetensors_write"]
opaque safeTensorsWrite! (path header : @& String) (tensors : @& Array RawTensor)
    (lengths : @& Array UInt64) : IO Unit

end Tyr.RawTensor
