import Lean.Data.Json
import Tyr.Core.FFI.Parquet
import Tyr.IO.Fetch

/-! Rows of a hub dataset split, read from the hub's parquet export, which
lays a split out as `<subset>/<split>/NNNN.parquet`. -/

namespace Tyr.Data.HubDataset

/-- The parquet files of split `split` of subset `subset` of the dataset
`entry` pins, fetched and verified into `root` (`token?` as in `Fetch.fetch`). -/
def fetch (root : System.FilePath) (entry : Fetch.Entry) (subset split : String)
    (token? : Option String := none) : IO (Array System.FilePath) := do
  Fetch.fetch root entry (token? := token?)
  let names := (entry.files.map (·.name)).filter fun name =>
    name.startsWith s!"{subset}/{split}/" && name.endsWith ".parquet"
  if names.isEmpty then
    throw <| IO.userError s!"{root}: the dataset has no files of {subset}/{split}"
  return names.map fun (name : String) => root / name

/-- The files a `manifest.json` in `dir` names, in its order: a split someone
else put there, used as it is and not verified. -/
def prepared (dir : System.FilePath) : IO (Array System.FilePath) := do
  let manifest := dir / "manifest.json"
  let names ← IO.ofExcept (((Lean.Json.parse (← IO.FS.readFile manifest)).bind
    (Lean.fromJson? (α := Array String))).mapError fun err => s!"{manifest}: {err}")
  return names.map fun (name : String) => dir / name

/-- The rows of a parquet file as JSON objects. -/
def readParquetToJson (file : System.FilePath) : IO (Array Lean.Json) := do
  (← Tyr.Parquet.readParquetAsJson file.toString).mapM fun row => IO.ofExcept (Lean.Json.parse row)

/-- The rows of `files`, file by file. -/
def rows (files : Array System.FilePath) : IO (Array Lean.Json) :=
  files.foldlM (init := #[]) fun rows file => return rows ++ (← readParquetToJson file)

end Tyr.Data.HubDataset
