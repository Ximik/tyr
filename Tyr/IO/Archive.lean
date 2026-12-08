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

/-- Extract `archives`, in order, into the new directory `dest`, dropping the
first `strip` components of every entry name. The entries are written to
`<dest>.partial`, which is renamed to `dest` once every entry is written, so
`dest` never holds a partial extraction. Fails if `dest` exists. -/
def extract (archives : Array System.FilePath) (dest : System.FilePath) (strip : Nat := 0) : IO Unit := do
  if ← dest.pathExists then
    throw <| IO.userError s!"extraction target exists: {dest}"
  let staging : System.FilePath := dest.toString ++ ".partial"
  if ← staging.pathExists then IO.FS.removeDirAll staging
  IO.FS.createDirAll staging
  for archive in archives do
    match ← Format.detect archive with
    | .zip => extractZip archive.toString staging.toString strip
    | .tarGz => extractTarGz archive.toString staging.toString strip
  IO.FS.rename staging dest

end Tyr.Archive
