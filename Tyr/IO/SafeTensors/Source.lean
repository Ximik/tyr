import Tyr.IO.SafeTensors.File
import Tyr.Core.Typed.Tensor

/-! A SafeTensors checkpoint opened once: its files and one table of every
tensor in them. The layout is read from the path, by one named sign:

- a file is a checkpoint of one file;
- a directory with `model.safetensors.index.json` is the shard set the index
  lists, and the index must agree with the shards' headers: every name in a
  header is in the index under that file, every name in the index is in the
  header of its file, and no name is in two files;
- a directory with `model.safetensors` is that file;
- a directory with both, or with neither, is an error.

No other file in a directory is read, and nothing is cached between opens. -/

namespace Tyr.SafeTensors

/-- An opened checkpoint: the path it was opened at and where each of its
tensors is stored. -/
structure Source where
  path : System.FilePath
  tensors : Std.HashMap String Stored

/-- `name` under the dotted tensor-name prefix `parent`. -/
def childName (parent name : String) : String :=
  if parent.isEmpty then name else parent ++ "." ++ name

namespace Source

private def storedOf (header : FileHeader) (entry : Entry) : Stored :=
  { file := header.path, dtype := entry.dtype, shape := entry.shape,
    offset := header.dataOffset + entry.dataStart, length := entry.dataEnd - entry.dataStart }

private def ofFile (path : System.FilePath) : IO Source := do
  let header ← readHeader path
  let tensors := header.entries.fold (fun m name entry => m.insert name (storedOf header entry)) {}
  return { path, tensors }

private def ofShards (dir : System.FilePath) (index : System.FilePath) : IO Source := do
  let weightMap ← readWeightMap index
  let names := (weightMap.map (·.2)).toList.eraseDups.toArray.qsort (· < ·)
  let mut listed : Std.HashMap String String := {}
  for (name, file) in weightMap do listed := listed.insert name file
  let mut problems : Array String := #[]
  let mut tensors : Std.HashMap String Stored := {}
  let mut owner : Std.HashMap String String := {}
  for file in names do
    let path := dir / file
    unless ← path.pathExists do
      problems := problems.push s!"shard '{file}' does not exist"
      continue
    let header ← readHeader path
    for (name, entry) in header.entries.toList do
      if let some other := owner[name]? then
        problems := problems.push s!"'{name}' is in both '{other}' and '{file}'"
      else
        match listed[name]? with
        | none => problems := problems.push s!"'{name}' of '{file}' is not in the index"
        | some indexed =>
          if indexed != file then
            problems := problems.push s!"'{name}' is in '{file}', the index says '{indexed}'"
        tensors := tensors.insert name (storedOf header entry)
        owner := owner.insert name file
  for (name, file) in weightMap do
    if !tensors.contains name && (← (dir / file).pathExists) then
      problems := problems.push s!"'{name}' is not in '{file}', where the index puts it"
  unless problems.isEmpty do
    let shown := problems.extract 0 20
    let more := if problems.size > 20 then s!"\n  … {problems.size - 20} more" else ""
    throw <| IO.userError s!"SafeTensors shard set {dir} disagrees with its index:\n  {"\n  ".intercalate shown.toList}{more}"
  return { path := dir, tensors }

/-- Open the checkpoint at `path` (see the module documentation for layouts). -/
def «open» (path : System.FilePath) : IO Source := do
  unless ← path.isDir do return ← ofFile path
  let index := path / "model.safetensors.index.json"
  let single := path / "model.safetensors"
  match ← index.pathExists, ← single.pathExists with
  | true, true =>
    throw <| IO.userError s!"{path} has both model.safetensors.index.json and model.safetensors"
  | true, false => ofShards path index
  | false, true => ofFile single
  | false, false =>
    throw <| IO.userError s!"{path} has neither model.safetensors.index.json nor model.safetensors"

def contains (src : Source) (name : String) : Bool :=
  src.tensors.contains name

/-- The first of `names` present in the checkpoint. -/
def find? (src : Source) (names : Array String) : Option String :=
  names.find? src.contains

/-- The dtype the first of `names` present is stored in, which must be a
standard real floating dtype. -/
def floatingDType (src : Source) (names : Array String) : IO RealFloatingDType := do
  let some name := src.find? names | throw <| IO.userError s!"{src.path}: none of {names}"
  let some stored := src.tensors[name]? | throw <| IO.userError s!"{src.path}: no tensor '{name}'"
  match RealFloatingDType.ofDType? stored.dtype with
  | .ok dtype => pure dtype
  | .error err => throw <| IO.userError s!"{src.path}: '{name}': {err}"

/-- Stored dtype and shape, without reading the tensor. -/
def spec? (src : Source) (name : String) : Option TensorSpec :=
  src.tensors[name]?.map fun stored => { shape := stored.shape, dtype := stored.dtype }

end Source

end Tyr.SafeTensors
