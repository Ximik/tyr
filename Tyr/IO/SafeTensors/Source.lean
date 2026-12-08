import Tyr.IO.SafeTensors.File
import Tyr.Core.Typed.Tensor

/-! A SafeTensors checkpoint opened once: its files and one table of every
tensor in them. The layout is read from the path, by one named sign:

- a file is a checkpoint of one file, except a file named
  `*.safetensors.index.json`, which is the shard set it lists;
- a directory with `model.safetensors.index.json` is the shard set the index
  lists, and the index must agree with the shards' headers: every name in a
  header is in the index under that file, every name in the index is in the
  header of its file, and no name is in two files;
- a directory with `model.safetensors` is that file;
- a directory with both, or with neither, is an error.

No other file in a directory is read, and nothing is cached between opens. -/

namespace Tyr.SafeTensors

/-- Where a checkpoint tensor is stored: a file of the checkpoint, and the
absolute byte range of its data in that file. -/
structure Stored where
  file : Nat
  dtype : DType
  shape : Shape
  offset : Nat
  length : Nat
  deriving Repr

structure Source where
  path : String
  files : Array String
  tensors : Std.HashMap String Stored

/-- `name` under the dotted tensor-name prefix `parent`. -/
def childName (parent name : String) : String :=
  if parent.isEmpty then name else parent ++ "." ++ name

namespace Source

private def storedOf (file : Nat) (header : FileHeader) (entry : Entry) : Stored :=
  { file, dtype := entry.dtype, shape := entry.shape,
    offset := header.dataOffset + entry.dataStart, length := entry.dataEnd - entry.dataStart }

private def ofFile (path : String) : IO Source := do
  let header ← readHeader path
  let tensors := header.entries.fold (fun m name entry => m.insert name (storedOf 0 header entry)) {}
  return { path, files := #[path], tensors }

private def ofShards (dir : System.FilePath) (index : System.FilePath) : IO Source := do
  let weightMap ← readWeightMap index
  let names := (weightMap.map (·.2)).toList.eraseDups.toArray.qsort (· < ·)
  let mut listed : Std.HashMap String String := {}
  for (name, file) in weightMap do listed := listed.insert name file
  let mut problems : Array String := #[]
  let mut tensors : Std.HashMap String Stored := {}
  for h : i in [:names.size] do
    let file := names[i]
    let path := dir / file
    unless ← path.pathExists do
      problems := problems.push s!"shard '{file}' does not exist"
      continue
    let header ← readHeader path.toString
    for (name, entry) in header.entries.toList do
      if let some other := tensors[name]? then
        problems := problems.push s!"'{name}' is in both '{(names[other.file]?).getD ""}' and '{file}'"
      else
        match listed[name]? with
        | none => problems := problems.push s!"'{name}' of '{file}' is not in the index"
        | some indexed =>
          if indexed != file then
            problems := problems.push s!"'{name}' is in '{file}', the index says '{indexed}'"
        tensors := tensors.insert name (storedOf i header entry)
  for (name, file) in weightMap do
    if !tensors.contains name && (← (dir / file).pathExists) then
      problems := problems.push s!"'{name}' is not in '{file}', where the index puts it"
  unless problems.isEmpty do
    let shown := problems.extract 0 20
    let more := if problems.size > 20 then s!"\n  … {problems.size - 20} more" else ""
    throw <| IO.userError s!"SafeTensors shard set {dir} disagrees with its index:\n  {"\n  ".intercalate shown.toList}{more}"
  return { path := dir.toString, files := names.map fun (f : String) => (dir / f).toString, tensors }

/-- Open the checkpoint at `path` (see the module documentation for layouts). -/
def «open» (path : String) : IO Source := do
  let p : System.FilePath := path
  unless ← p.isDir do
    if path.endsWith ".safetensors.index.json" then
      return ← ofShards (p.parent.getD ".") p
    return ← ofFile path
  let index := p / "model.safetensors.index.json"
  let single := p / "model.safetensors"
  match ← index.pathExists, ← single.pathExists with
  | true, true =>
    throw <| IO.userError s!"{path} has both model.safetensors.index.json and model.safetensors"
  | true, false => ofShards p index
  | false, true => ofFile single.toString
  | false, false =>
    throw <| IO.userError s!"{path} has neither model.safetensors.index.json nor model.safetensors"

def contains (src : Source) (name : String) : Bool :=
  src.tensors.contains name

/-- The first of `names` present in the checkpoint. -/
def find? (src : Source) (names : Array String) : Option String :=
  names.find? src.contains

def resolve (src : Source) (names : Array String) : IO String :=
  match src.find? names with
  | some name => return name
  | none => throw <| IO.userError s!"SafeTensors: none of {names} in {src.path}"

/-- Stored dtype and shape, without reading the tensor. -/
def spec? (src : Source) (name : String) : Option TensorSpec :=
  src.tensors[name]?.map fun stored => { shape := stored.shape, dtype := stored.dtype }

private def fail {α : Type} (src : Source) (name message : String) : IO α :=
  throw <| IO.userError s!"SafeTensors tensor '{name}' in {src.path}: {message}"

/-- The raw tensors `stored` on `device`, in order, read in one native call. -/
def readMany (src : Source) (stored : Array Stored) (device : Device) : IO RawTensor.SafeTensorsLoad :=
  RawTensor.safeTensorsLoad src.files (stored.map (·.file)) (stored.map (·.offset))
    (stored.map (·.length)) (stored.map (·.dtype)) (stored.map (·.shape)) device

private def read (src : Source) (name : String) (stored : Stored) (shape : Shape) (device : Device) :
    IO (Tensor ⟨shape, stored.dtype, device⟩) := do
  if stored.shape != shape then
    src.fail name s!"Expected shape {shape}, got {stored.shape}"
  let loaded ← src.readMany #[stored] device
  let some raw := loaded.tensors[0]? | src.fail name "the native load returned nothing"
  return Tensor.ofRaw! raw

/-- Load `name` with its stored dtype; `none` only when the checkpoint has no such tensor. -/
def load? (src : Source) (name : String) (shape : Shape) (device : Device := .CPU) :
    IO (Option (SomeDTypeTensor shape device)) := do
  let some stored := src.tensors[name]? | return none
  return some ⟨stored.dtype, ← src.read name stored shape device⟩

def load (src : Source) (name : String) (shape : Shape) (device : Device := .CPU) :
    IO (SomeDTypeTensor shape device) := do
  let some tensor ← src.load? name shape device | src.fail name "not found"
  return tensor

/-- Like `load?`, additionally requiring the stored dtype to be `spec.dtype`. -/
def loadAs? (src : Source) (name : String) (spec : TensorSpec) (device : Device := .CPU) :
    IO (Option (Tensor ⟨spec.shape, spec.dtype, device⟩)) := do
  let some stored := src.tensors[name]? | return none
  if h : stored.dtype = spec.dtype then
    return some (h ▸ (← src.read name stored spec.shape device))
  src.fail name s!"Expected dtype {spec.dtype}, got {stored.dtype}"

def loadAs (src : Source) (name : String) (spec : TensorSpec) (device : Device := .CPU) :
    IO (Tensor ⟨spec.shape, spec.dtype, device⟩) := do
  let some tensor ← src.loadAs? name spec device | src.fail name "not found"
  return tensor

end Source

end Tyr.SafeTensors
