import Tyr.Core.FFI.SafeTensors
import Tyr.Core.Typed.Tensor
import Lean.Data.Json

/-!
SafeTensors files: an 8-byte little-endian header size, a JSON header giving
each tensor's dtype, shape and byte range, then the tensor data. Lean parses
and writes the header; `Tyr.Core.FFI.SafeTensors` only moves tensor bytes.
Dtype names and element widths come from `DType.safeTensorFormat?`.

A header is accepted only if it is a JSON object whose entries have a known
dtype, a shape and a byte range inside the data buffer of exactly the length
the shape and dtype give, and whose `__metadata__`, if present, maps strings
to strings, and whose ranges do not overlap, as the format's specification
requires. The specification also forbids bytes of the buffer that belong to no
tensor and repeated names; Tyr accepts both on purpose.
Reading a tensor needs only its own range, and a repeated name means what
Lean's JSON parser makes of it, the last entry, rather than an error a reader
would have to work around.
-/

namespace Tyr.SafeTensors

open Lean

/-- Maximum JSON header size accepted (100 MiB). -/
def maxHeaderBytes : Nat := 100 * 1024 * 1024

/-- One tensor's header entry. The byte range is relative to the data section. -/
structure Entry where
  dtype : DType
  numeric : DType.Numeric dtype
  shape : Shape
  dataStart : Nat
  dataEnd : Nat
  deriving Repr

/-- The parsed header of one SafeTensors file. -/
structure FileHeader where
  path : System.FilePath
  /-- File offset of the data section. -/
  dataOffset : Nat
  entries : Std.HashMap String Entry
  /-- The header's `__metadata__`, empty if it has none. -/
  metadata : Array (String × String)

private def readU64LE? (bytes : ByteArray) (offset : Nat) : Option UInt64 :=
  if offset + 8 > bytes.size then
    none
  else
    some <| (List.range 8).foldl
      (fun acc i => acc ||| (((bytes[offset + i]?).getD 0).toUInt64 <<< (8 * i).toUInt64)) 0

private def readBytes (handle : IO.FS.Handle) (count : Nat) : IO ByteArray := do
  let mut bytes := ByteArray.empty
  while bytes.size < count do
    let chunk ← handle.read (count - bytes.size).toUSize
    if chunk.isEmpty then break
    bytes := bytes ++ chunk
  pure bytes

private def parseEntry (name : String) (json : Json) (dataSize : Nat) : Except String Entry := do
  let some dtypeJson := (json.getObjVal? "dtype").toOption
    | throw s!"entry '{name}' is missing 'dtype'"
  let .str tag := dtypeJson
    | throw s!"entry '{name}' has non-string 'dtype'"
  let found : Option ((dtype : DType) × PLift (DType.Numeric dtype) × Nat) :=
    DType.all.findSome? fun dtype =>
      match h : dtype.safeTensorFormat? with
      | some (t, w) =>
        if t == tag then some ⟨dtype, ⟨DType.numeric_of_safeTensorFormat (by simp [h])⟩, w⟩ else none
      | none => none
  let some ⟨dtype, numeric, width⟩ := found
    | throw s!"entry '{name}' has unsupported dtype '{tag}'"
  let some shapeJson := (json.getObjVal? "shape").toOption
    | throw s!"entry '{name}' is missing 'shape'"
  let some dims := (fromJson? shapeJson : Except String (Array Nat)).toOption
    | throw s!"entry '{name}' has a malformed 'shape'"
  let some offsetsJson := (json.getObjVal? "data_offsets").toOption
    | throw s!"entry '{name}' is missing 'data_offsets'"
  let some #[dataStart, dataEnd] := (fromJson? offsetsJson : Except String (Array Nat)).toOption
    | throw s!"entry '{name}' has malformed 'data_offsets'"
  if dataStart > dataEnd then
    throw s!"entry '{name}' has an invalid data_offsets range"
  if dataEnd > dataSize then
    throw s!"entry '{name}' exceeds the file's data section (truncated file)"
  if dataEnd - dataStart != dims.foldl (· * ·) 1 * width then
    throw s!"entry '{name}': data size mismatch (offset range {dataEnd - dataStart} bytes)"
  pure { dtype, numeric := numeric.down, shape := dims, dataStart, dataEnd }

private def parseMetadata (json : Json) : Except String (Array (String × String)) := do
  let .obj fields := json | throw "'__metadata__' is not an object"
  fields.toArray.mapM fun (key, value) => do
    let .str value := value | throw s!"'__metadata__' value of '{key}' is not a string"
    pure (key, value)

/-- No two nonempty ranges share a byte. -/
private def checkOverlap (entries : Std.HashMap String Entry) : Except String Unit := do
  let ranges := entries.toArray.filter (fun (_, e) => e.dataStart < e.dataEnd)
    |>.qsort (fun a b => a.2.dataStart < b.2.dataStart)
  let mut covered := 0
  for (name, entry) in ranges do
    if entry.dataStart < covered then
      throw s!"entry '{name}' overlaps the data of another tensor"
    covered := entry.dataEnd

/-- Parse and validate the header of the SafeTensors file at `path`. -/
def readHeader (path : System.FilePath) : IO FileHeader := do
  let invalid (message : String) : IO.Error :=
    IO.userError s!"Invalid SafeTensors file '{path}': {message}"
  let handle ← IO.FS.Handle.mk path .read
  let some headerSize := readU64LE? (← readBytes handle 8) 0
    | throw (invalid "missing 8-byte header size")
  let headerSize := headerSize.toNat
  if headerSize > maxHeaderBytes then
    throw (invalid s!"header exceeds {maxHeaderBytes}-byte limit")
  let fileSize := (← path.metadata).byteSize.toNat
  if 8 + headerSize > fileSize then
    throw (invalid s!"header exceeds file size ({headerSize} bytes)")
  let headerBytes ← readBytes handle headerSize
  if headerBytes.size != headerSize then
    throw (invalid "truncated header")
  let some text := String.fromUTF8? headerBytes
    | throw (invalid "header is not UTF-8")
  unless text.startsWith "{" do
    throw (invalid "header does not start with '{'")
  let json ← match Json.parse text with
    | .ok json => pure json
    | .error err => throw (invalid s!"failed to parse header JSON: {err}")
  let .obj kvs := json
    | throw (invalid "header is not a JSON object")
  let dataOffset := 8 + headerSize
  let dataSize := fileSize - dataOffset
  let mut entries : Std.HashMap String Entry := {}
  let mut metadata := #[]
  for (name, entryJson) in kvs.toList do
    if name == "__metadata__" then
      match parseMetadata entryJson with
      | .ok m => metadata := m
      | .error message => throw (invalid message)
    else
      match parseEntry name entryJson dataSize with
      | .ok entry => entries := entries.insert name entry
      | .error message => throw (invalid message)
  if let .error message := checkOverlap entries then
    throw (invalid message)
  pure { path, dataOffset, entries, metadata }

private def hasWindowsDrivePrefix (path : String) : Bool :=
  match path.toList with
  | c :: ':' :: _ => c.isAlpha
  | _ => false

private def hasPathSegment (path segment : String) : Bool :=
  (path.splitOn "/").contains segment || (path.splitOn "\\").contains segment

/-- The `weight_map` of a `model.safetensors.index.json`: each tensor's shard file.
Shard files must be relative `.safetensors` paths that stay inside the index's directory. -/
def readWeightMap (indexPath : System.FilePath) : IO (Array (String × String)) := do
  let invalid (message : String) : IO.Error :=
    IO.userError s!"Invalid SafeTensors index '{indexPath}': {message}"
  let json ← match Json.parse (← IO.FS.readFile indexPath) with
    | .ok json => pure json
    | .error err => throw (invalid s!"failed to parse JSON: {err}")
  let some weightMapJson := (json.getObjVal? "weight_map").toOption
    | throw (invalid "missing 'weight_map'")
  let .obj weightMap := weightMapJson
    | throw (invalid "'weight_map' must be a JSON object")
  if weightMap.isEmpty then
    throw (invalid "'weight_map' is empty")
  let mut out : Array (String × String) := #[]
  for (name, fileJson) in weightMap.toList do
    let .str file := fileJson
      | throw (invalid s!"tensor '{name}' has non-string shard filename")
    if file.isEmpty then
      throw (invalid s!"tensor '{name}' maps to an empty shard filename")
    if file.startsWith "/" || file.startsWith "\\" || hasWindowsDrivePrefix file ||
        hasPathSegment file ".." || hasPathSegment file "." then
      throw (invalid s!"unsafe shard path '{file}' (must be relative and stay within the directory)")
    if (System.FilePath.mk file).extension != some "safetensors" then
      throw (invalid s!"shard '{file}' must use '.safetensors' extension")
    out := out.push (name, file)
  pure out

/-- The tensors `reads` name, in order, on `device`, each with its read's shape
and dtype. -/
def read (reads : Array Read) (device : Device) : IO (Array (Sigma Tensor)) := do
  let tensors ← RawTensor.safeTensorsLoad reads device
  pure <| (reads.zip tensors).map fun (read, tensor) =>
    (Tensor.ofRaw! tensor : Tensor ⟨read.stored.shape, read.dtype, device⟩).toSome

/-- A tensor whose dtype SafeTensors stores. -/
abbrev Storable := { tensor : RawTensor // tensor.dtype.safeTensorFormat?.isSome }

/-- The byte size of `tensor`: its element count times its dtype's width. -/
def Storable.length (tensor : Storable) : Nat :=
  match h : tensor.1.dtype.safeTensorFormat? with
  | some (_, width) => tensor.1.runtimeShape.foldl (· * ·) 1 * width
  | none => absurd tensor.2 (by simp [h])

/-- Write a SafeTensors file at `path`: the header's byte size, `header`, then
each tensor's bytes in order. -/
def write (path header : String) (tensors : Array Storable) : IO Unit :=
  RawTensor.safeTensorsWrite! path header (tensors.map (·.1)) (tensors.map (·.length.toUInt64))

end Tyr.SafeTensors

namespace Tyr.RawTensor

open Lean Tyr.SafeTensors

/-- A tensor to write: its header fields, and its position among the tensors given. -/
private structure Output where
  name : String
  tensor : SafeTensors.Storable
  tag : String
  width : Nat
  shape : Shape
  length : Nat
  index : Nat

/-- The order of the data section: tensors of whole 64-byte blocks first, then
the widest element first, then the order given. -/
private def Output.before (a b : Output) : Bool :=
  let whole (o : Output) := o.length % 64 == 0
  if whole a != whole b then whole a
  else if a.width != b.width then a.width > b.width
  else a.index < b.index

/-- Write `tensors` to the SafeTensors file at `path`, replacing it. Names must
be nonempty and distinct. The header is padded with spaces so the data starts
at a 64-byte boundary, and tensors whose byte size is a multiple of 64 come
first, so each of them starts at a 64-byte boundary and reads back as a view;
the rest follow, widest element first. The file is written under a temporary
name and renamed, so a reader that mapped the old file keeps its bytes. -/
def saveSafeTensors (path : System.FilePath) (tensors : Array (String × RawTensor)) : IO Unit := do
  let mut names : Std.HashSet String := {}
  let mut outputs : Array Output := #[]
  for (name, tensor) in tensors do
    if name.isEmpty then
      throw <| IO.userError "SafeTensors save error: tensor name cannot be empty."
    if names.contains name then
      throw <| IO.userError s!"SafeTensors save error: tensor name '{name}' appears twice."
    match h : tensor.dtype.safeTensorFormat? with
    | none => throw <| IO.userError s!"SafeTensors save error: unsupported dtype for tensor '{name}'."
    | some (tag, width) =>
      names := names.insert name
      let storable : SafeTensors.Storable := ⟨tensor, by simp [h]⟩
      outputs := outputs.push
        { name, tensor := storable, tag, width, shape := tensor.runtimeShape, length := storable.length,
          index := outputs.size }
  let ordered := outputs.qsort Output.before
  let mut entries : List (String × Json) := []
  let mut offset := 0
  for output in ordered do
    entries := (output.name, Json.mkObj [("dtype", Json.str output.tag), ("shape", toJson output.shape),
      ("data_offsets", toJson #[offset, offset + output.length])]) :: entries
    offset := offset + output.length
  let header := (Json.mkObj entries).compress
  let header := header.pushn ' ' ((64 - (8 + header.utf8ByteSize) % 64) % 64)
  let staging : System.FilePath := s!"{path}.{← IO.Process.getPID}.tmp"
  try
    SafeTensors.write staging.toString header (ordered.map (·.tensor))
    IO.FS.rename staging path
  catch err =>
    if ← staging.pathExists then IO.FS.removeFile staging
    throw err

/-- Write `input` as the only tensor of a new SafeTensors file at `path`. -/
def saveSafeTensor (path : System.FilePath) (name : String) (input : RawTensor) : IO Unit :=
  saveSafeTensors path #[(name, input)]

end Tyr.RawTensor

namespace Tyr.Tensor

def saveSafeTensor {σ : StaticSpec} (input : Tensor σ) (path : System.FilePath) (name : String) : IO Unit :=
  RawTensor.saveSafeTensor path name input.raw

end Tyr.Tensor
