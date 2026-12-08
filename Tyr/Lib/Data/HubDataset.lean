import Lean.Data.Json
import Tyr.Core.FFI.Parquet
import Tyr.IO.Fetch
import Tyr.IO.Log

/-! Rows of a hub dataset split, read from the hub's parquet export. -/

namespace Tyr.Data.HubDataset

open Tyr.Log

/-- The parquet files of split `split` of subset `subset` of the hub dataset
`repoId`, under `base/task_data/<repo with / as -->`, as the hub's export lays
them out (`<subset>/<split>/NNNN.parquet`). A directory
`<subset>/<split>` that holds a `manifest.json` naming its files is used as it
is; otherwise the entry of `lock` whose source is the dataset is fetched and
verified. -/
def files (base : System.FilePath) (repoId subset split : String)
    (lock : System.FilePath) (log : Handlers := {}) : IO (Array System.FilePath) := do
  let root := base / "task_data" / repoId.replace "/" "--"
  let dir := root / subset / split
  let manifest := dir / "manifest.json"
  if ← manifest.pathExists then
    let names ← IO.ofExcept ((Lean.Json.parse (← IO.FS.readFile manifest)).bind
      (Lean.fromJson? (α := Array String)))
    return names.map fun (n : String) => dir / n
  let entries := (← Fetch.Lock.read lock).entries.toArray
  let isDataset (e : Fetch.Entry) : Bool := match e.origin with
    | .huggingface repo _ => repo == s!"datasets/{repoId}"
    | .url _ => false
  let some (_, entry) := entries.find? fun (_, e) => isDataset e
    | throw <| IO.userError s!"{lock}: no entry for the dataset {repoId}"
  Fetch.fetch root entry (log := log)
  let names := entry.files.filterMap fun (name, _) =>
    if name.startsWith s!"{subset}/{split}/" && name.endsWith ".parquet" then some name else none
  if names.isEmpty then
    throw <| IO.userError s!"{lock}: the dataset {repoId} has no files of {subset}/{split}"
  return names.map fun (n : String) => root / n

/-- The rows of a parquet file as JSON objects. -/
def readParquetToJson (filePath : String) : IO (Array Lean.Json) := do
  (← Tyr.Data.Parquet.readParquetAsJson filePath).mapM fun row => IO.ofExcept (Lean.Json.parse row)

/-- The rows of split `split` of subset `subset` of the hub dataset `repoId`
(`files`), file by file. -/
def load (base : System.FilePath) (repoId subset split : String) (lock : System.FilePath)
    (log : Handlers := {}) :
    IO (Array Lean.Json) := do
  (← files base repoId subset split lock log).foldlM (init := #[]) fun rows f =>
    return rows ++ (← readParquetToJson f.toString)

end Tyr.Data.HubDataset
