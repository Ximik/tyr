import Tyr.Core.FFI.RawTensor

/-! Native SafeTensors byte transfer. Headers are parsed and written in Lean
(`Tyr.IO.SafeTensors.File`); native code only moves tensor data. -/

namespace Tyr.SafeTensors

/-- Where a tensor is stored: a file, and the absolute byte range of its data
in that file. -/
structure Stored where
  file : System.FilePath
  dtype : DType
  shape : Shape
  offset : Nat
  length : Nat
  deriving Repr

end Tyr.SafeTensors

namespace Tyr.RawTensor

/-- The tensors `stored`, in order, on `device`. On the CPU a tensor whose
bytes start at a 64-byte boundary, the alignment of every tensor libtorch
allocates, is a view of a private mapping of its file. Any other tensor is copied. A
value update never writes into a view: it copies its destination first, as it
does for every tensor whose storage libtorch did not allocate. A file must not
change while a view of it lives. Fails unless
every length is its tensor's byte size and lies inside its file. -/
@[extern "lean_tyr_safetensors_load"]
opaque safeTensorsLoad (stored : @& Array SafeTensors.Stored) (device : @& Device) :
    IO (Array RawTensor)

/-- Write a SafeTensors file: the header's byte size, the header, then each
tensor's contiguous CPU bytes in order. Fails unless each tensor's byte size is
its entry in `lengths`. -/
@[extern "lean_torch_safetensors_write"]
opaque safeTensorsWrite (path header : @& String) (tensors : @& Array RawTensor)
    (lengths : @& Array UInt64) : IO Unit

end Tyr.RawTensor
