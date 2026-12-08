import Tyr.Core.FFI.RawTensor

/-! Native SafeTensors byte transfer. Headers are parsed and written in Lean
(`Tyr.IO.SafeTensors.File`); native code only moves tensor data. -/

namespace Tyr.RawTensor

/-- What `safeTensorsLoad` returned and how its bytes travelled. -/
structure SafeTensorsLoad where
  tensors : Array RawTensor
  /-- Bytes returned as views of a file mapping. -/
  viewBytes : Nat
  /-- Bytes copied on the CPU because they do not start at a 64-byte boundary. -/
  unalignedBytes : Nat
  /-- Bytes read from files and moved to another device. -/
  movedBytes : Nat

/-- Tensor `i` is `lengths[i]` bytes at file offset `offsets[i]` of
`files[fileIndex[i]]`, of `dtypes[i]` and `shapes[i]`, on `device`. On the CPU
a tensor whose bytes start at a 64-byte boundary, the alignment of every
tensor libtorch allocates, is a view of a private mapping of the file: writing
to it changes neither the file nor other views. Any other tensor is copied.
The file must not change while a view of it lives. Fails unless every length
is its tensor's byte size and lies inside its file. -/
@[extern "lean_tyr_safetensors_load"]
opaque safeTensorsLoad (files : @& Array String) (fileIndex offsets lengths : @& Array Nat)
    (dtypes : @& Array DType) (shapes : @& Array Shape) (device : @& Device) : IO SafeTensorsLoad

/-- Write a SafeTensors file: the header's byte size, the header, then each
tensor's contiguous CPU bytes in order. Fails unless each tensor's byte size is
its entry in `lengths`. -/
@[extern "lean_torch_safetensors_write"]
opaque safeTensorsWrite (path header : @& String) (tensors : @& Array RawTensor)
    (lengths : @& Array UInt64) : IO Unit

end Tyr.RawTensor
