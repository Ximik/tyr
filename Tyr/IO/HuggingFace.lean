/-
  Tyr/IO/HuggingFace.lean

  HuggingFace dataset loading via parquet files using FFI.

  Uses the Apache Arrow parquet reader via C++ FFI bindings,
  avoiding the need for Python dependencies.
-/
import Tyr.IO.Download
import Tyr.Core.FFI.Parquet
import Tyr.IO.Log
import Lean.Data.Json
open Tyr.Path

namespace Tyr.HuggingFace

open Tyr.Download
open Tyr.Data.Parquet (readParquetAsJson readRowGroupAsJson getParquetMetadata)
open Tyr.Log

/-- The rows of a parquet file as JSON objects. -/
def readParquetToJson (filePath : String) : IO (Array Lean.Json) := do
  (← readParquetAsJson filePath).mapM fun row => IO.ofExcept (Lean.Json.parse row)

/-- The rows of a hub dataset split (`ensureHubParquet`) under
`base/task_data/<repo with / as -->/<subset>/<split>`, shard by shard. -/
def loadHubDataset (base : System.FilePath) (repoId : String) (subset : String := "default")
    (split : String := "train") (log : Handlers := {}) : IO (Array Lean.Json) := do
  let dir := base / "task_data" / repoId.replace "/" "--" / subset / split
  let files ← ensureHubParquet dir repoId subset split log
  files.foldlM (init := #[]) fun rows f => return rows ++ (← readParquetToJson f.toString)

/-- Load JSONL file from local path -/
def loadJsonlFromFile (path : String) : IO (Array Lean.Json) := do
  let expandedPath ← expandHome path
  let content ← IO.FS.readFile ⟨expandedPath⟩
  let lines := content.splitOn "\n" |>.filter (!·.isEmpty)
  let mut jsons : Array Lean.Json := #[]
  for line in lines do
    match Lean.Json.parse line with
    | .ok json => jsons := jsons.push json
    | .error _ => pure ()
  return jsons

/-- Get string field from JSON object -/
def getJsonString (json : Lean.Json) (field : String) : Option String :=
  (json.getObjValAs? String field).toOption

def getJsonNat (json : Lean.Json) (field : String) : Option Nat :=
  (json.getObjValAs? Nat field).toOption

def getJsonBool (json : Lean.Json) (field : String) : Option Bool :=
  (json.getObjValAs? Bool field).toOption

def getJsonStringArray (json : Lean.Json) (field : String) : Option (Array String) :=
  (json.getObjValAs? (Array String) field).toOption

end Tyr.HuggingFace
