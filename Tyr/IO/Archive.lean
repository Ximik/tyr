import Tyr.Core.FFI.Archive

/-! Archive extraction into a directory that appears only when it is complete.
An archive's format is read from its first bytes, not from its name. -/

namespace Tyr.Archive

/-- The archive formats `extract` reads. -/
inductive Format where
  | zip
  | tarGz
  deriving Repr, BEq

/-- The format of the archive at `path`: gzip data starts with `1f 8b`, a zip
archive with `PK`. Anything else is an error. -/
def Format.detect (path : System.FilePath) : IO Format := do
  let handle ← IO.FS.Handle.mk path .read
  let head ← handle.read 2
  match head.toList with
  | [0x1f, 0x8b] => return .tarGz
  | [0x50, 0x4b] => return .zip
  | _ => throw <| IO.userError s!"{path}: neither gzip nor zip data"

/-- Extract `archives`, in order, into the new directory `dest`. With
`lift`, if everything extracted lies in one top-level directory, `dest` is
that directory, not its parent. The entries are written to `<dest>.partial`,
and `dest` appears by a rename once every entry is written, so it never holds
a partial extraction. Fails if `dest` exists. -/
def extract (archives : Array System.FilePath) (dest : System.FilePath) (lift : Bool := false) :
    IO Unit := do
  if ← dest.pathExists then
    throw <| IO.userError s!"extraction target exists: {dest}"
  let staging : System.FilePath := dest.toString ++ ".partial"
  if ← staging.pathExists then IO.FS.removeDirAll staging
  IO.FS.createDirAll staging
  for archive in archives do
    match ← Format.detect archive with
    | .zip => extractZip archive.toString staging.toString
    | .tarGz => extractTarGz archive.toString staging.toString
  if lift then
    if let #[only] ← staging.readDir then
      if ← only.path.isDir then
        IO.FS.rename only.path dest
        IO.FS.removeDirAll staging
        return
  IO.FS.rename staging dest

end Tyr.Archive
