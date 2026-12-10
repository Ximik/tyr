import Tyr.Core.FFI.Parquet

/-! Parquet files: listing a directory of them. Reading goes through the native
reader (`getParquetMetadata`, `readRowGroup`, …). -/

namespace Tyr.Parquet

/-- The regular files of `dir` whose extension is `parquet`, as paths under
`dir`, sorted by name. -/
def listFiles (dir : System.FilePath) : IO (Array System.FilePath) := do
  unless ← dir.isDir do throw <| IO.userError s!"not a directory: {dir}"
  let mut files := #[]
  for entry in ← dir.readDir do
    if entry.path.extension == some "parquet" && !(← entry.path.isDir) then
      files := files.push entry.path
  return files.qsort (·.toString < ·.toString)

end Tyr.Parquet
