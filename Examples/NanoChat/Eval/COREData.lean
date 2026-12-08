/-
  Examples/NanoChat/Eval/COREData.lean

  The CORE eval bundle (`eval_bundle.zip`, unpacked under the base
  directory): the tasks of `core.yaml`, each task's random baseline in
  `eval_meta_data.csv` and its examples in `eval_data/<dataset_uri>`.
  `core.yaml` is read as the bundle writes it: a list of `key: value` blocks
  under `icl_tasks:`, values plain, double-quoted or `[n]`.
-/
import Examples.NanoChat.Eval.CORE
import Tyr.IO.Fetch
import Examples.NanoChat.Data

namespace Examples.NanoChat.Eval.COREData

open Lean Examples.NanoChat.Eval.CORE

/-- The bundle's directory `<base>/eval_bundle`. A directory already there is
used as it is; otherwise the entry `core-eval-bundle` of `data.lock.json` is
fetched, verified and unpacked into it. -/
def ensureBundle (base : System.FilePath) : IO System.FilePath := do
  let dir := base / "eval_bundle"
  if ← dir.pathExists then return dir
  let entry ← IO.ofExcept ((← Tyr.Fetch.Lock.read Data.dataLock).entry "core-eval-bundle")
  Tyr.Fetch.fetch dir entry (log := { onInfo := IO.println })
  return dir

private def scalar (v : String) : Except String String :=
  if v.startsWith "\"" then Json.parse v >>= fun j => j.getStr? else pure v

/-- The tasks of `core.yaml`. -/
def parseConfig (text : String) : Except String (Array TaskMeta) := do
  let mut blocks : Array (List (String × String)) := #[]
  let mut current : Option (List (String × String)) := none
  for line in text.splitOn "\n" do
    let t := line.trimAscii.toString
    if t.isEmpty || t == "icl_tasks:" then continue
    if t == "-" then
      if let some b := current then blocks := blocks.push b
      current := some []
    else
      match t.splitOn ": " with
      | key :: rest => current := current.map (· ++ [(key, ": ".intercalate rest)])
      | [] => pure ()
  if let some b := current then blocks := blocks.push b
  blocks.mapM fun b => do
    let get (k : String) : Except String String := match b.lookup k with
      | some v => scalar v
      | none => throw s!"a task without {k}"
    let some taskType := TaskType.ofString? (← get "icl_task_type") | throw s!"unknown task type {← get "icl_task_type"}"
    let shots ← get "num_fewshot"
    let some numFewshot := ((shots.drop 1).dropEnd 1).toString.trimAscii.toString.toNat?
      | throw s!"num_fewshot {shots}"
    pure { label := ← get "label", taskType, datasetUri := ← get "dataset_uri", numFewshot
           delimiter := ← match b.lookup "continuation_delimiter" with
             | some v => scalar v
             | none => pure " " }

/-- The fields of one CSV record from `i`, and where the next starts. -/
private partial def record (s : Array Char) (i : Nat) (fields : Array String := #[]) (field : String := "")
    (quoted : Bool := false) : Array String × Nat :=
  if h : i < s.size then
    let c := s[i]
    if quoted then
      if c == '"' then
        if s[i + 1]? == some '"' then record s (i + 2) fields (field.push '"') true
        else record s (i + 1) fields field false
      else record s (i + 1) fields (field.push c) true
    else if c == '"' then record s (i + 1) fields field true
    else if c == ',' then record s (i + 1) (fields.push field) "" false
    else if c == '\n' then (fields.push field, i + 1)
    else if c == '\r' then record s (i + 1) fields field false
    else record s (i + 1) fields (field.push c) false
  else (fields.push field, i)

/-- `Random baseline` by `Eval Task` in `eval_meta_data.csv`. -/
def parseBaselines (text : String) : Except String (List (String × Float)) := do
  let s := text.toList.toArray
  let (header, start) := record s 0
  let some task := header.idxOf? "Eval Task" | throw "no Eval Task column"
  let some base := header.idxOf? "Random baseline" | throw "no Random baseline column"
  let mut i := start
  let mut out := []
  while i < s.size do
    let (fields, next) := record s i
    i := next
    if let (some t, some b) := (fields[task]?, fields[base]?) then
      match Json.parse b.trimAscii.toString with
      | .ok (.num n) => out := out ++ [(t, n.toFloat)]
      | _ => throw s!"baseline '{b}' of {t}"
  pure out

def loadConfig (bundle : System.FilePath) : IO (Array TaskMeta) := do
  IO.ofExcept (parseConfig (← IO.FS.readFile (bundle / "core.yaml")))

def loadBaselines (bundle : System.FilePath) : IO (List (String × Float)) := do
  IO.ofExcept (parseBaselines (← IO.FS.readFile (bundle / "eval_meta_data.csv")))

/-- The examples of a task, one JSON object per line. -/
def loadData (bundle : System.FilePath) (task : TaskMeta) : IO (Array (Item task.taskType)) := do
  let lines := (← IO.FS.readFile (bundle / "eval_data" / task.datasetUri)).splitOn "\n"
  (lines.filter (!·.trimAscii.isEmpty)).toArray.mapM fun l =>
    IO.ofExcept ((Json.parse l.trimAscii.toString).bind (Item.ofJson? task.taskType))

end Examples.NanoChat.Eval.COREData
