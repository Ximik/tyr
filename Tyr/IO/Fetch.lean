import Lean.Data.Json
import Std.Data.HashMap
import Tyr.IO.Archive
import Tyr.IO.HuggingFace
import Tyr.IO.Http

/-! Files pinned by a lock, fetched into a plain directory.

A lock is `{"entries": {key: entry, …}}`. Every entry is a source and the
SHA-256 of each of its files, by name:

- `"source": {"huggingface": repo, "revision": commit}`: file `name` is
  `<hub>/<repo>/resolve/<commit>/<name>`; a dataset repository is named
  `datasets/<owner>/<name>`, as the hub names it;
- `"source": {"url": url}`: the entry has exactly one file, downloaded from `url`.

With `"unpack": true` the files are archives (gzip-compressed tar or zip, told
apart by their first bytes) and the directory holds their contents without
their top-level directory, not the archives.

`fetch` makes a directory hold the files of an entry: a file appears under
its name only after its hash matched, and `.verified/<name>` records the hash
it was checked against, so a verified file is not read again. Concurrent
fetches into one directory wait for each other on `<directory>.lock`. -/

namespace Tyr.Fetch

open Lean

/-- Where the files of an entry come from. -/
inductive Origin where
  | huggingface (repo revision : String)
  | url (url : String)
  deriving Repr, BEq

/-- A file of an entry: its name inside the entry's directory and its
SHA-256 as lowercase hex. -/
structure File where
  name : String
  sha256 : String
  deriving Repr, BEq

/-- A lock entry: its origin, its files in name order, and whether the files
are archives to unpack. -/
structure Entry where
  origin : Origin
  files : Array File
  unpack : Bool := false
  deriving Repr, BEq

/-- Entries by key. -/
structure Lock where
  entries : Std.HashMap String Entry

private def isHex (length : Nat) (s : String) : Bool :=
  s.length == length && s.all fun c => c.isDigit || ('a' ≤ c && c ≤ 'f')

/-- A name inside an entry's directory: relative, without `.` or `..`
components, and not in the directory's bookkeeping. -/
private def isSafeName (name : String) : Bool :=
  let parts := name.splitOn "/"
  !name.isEmpty && !name.startsWith "/" && !(name.any (· == '\\')) &&
    parts.all (fun p => !p.isEmpty && p != "." && p != "..") &&
    parts.headD "" != ".verified" && parts.headD "" != ".partial"

private def parseOrigin (key : String) (json : Json) : Except String Origin := do
  let field (name : String) : Except String String :=
    (json.getObjValAs? String name).mapError fun err => s!"{key}: source.{name}: {err}"
  match json.getObjVal? "huggingface", json.getObjVal? "url" with
  | .ok _, .error _ =>
    let revision ← field "revision"
    unless isHex 40 revision do throw s!"{key}: revision is not a commit hash: {revision}"
    return .huggingface (← field "huggingface") revision
  | .error _, .ok _ => return .url (← field "url")
  | _, _ => throw s!"{key}: source must have exactly one of `huggingface` and `url`"

private def parseEntry (key : String) (json : Json) : Except String Entry := do
  let .ok sourceJson := json.getObjVal? "source" | throw s!"{key}: no source"
  let origin ← parseOrigin key sourceJson
  let .ok (.obj files) := json.getObjVal? "files"
    | throw s!"{key}: files: expected an object of names and hashes"
  let mut out : Array File := #[]
  for (name, hash) in files.toArray do
    let .str hash := hash | throw s!"{key}: {name}: expected a hash string"
    unless isSafeName name do throw s!"{key}: unsafe file name: {name}"
    unless isHex 64 hash do throw s!"{key}: {name}: not a lowercase SHA-256: {hash}"
    out := out.push { name, sha256 := hash }
  if out.isEmpty then throw s!"{key}: no files"
  if let .url _ := origin then
    unless out.size == 1 do throw s!"{key}: a url source has exactly one file"
  let unpack ← match json.getObjVal? "unpack" with
    | .ok (.bool b) => pure b
    | .ok _ => throw s!"{key}: unpack: expected a boolean"
    | .error _ => pure false
  return { origin, files := out.qsort (·.name < ·.name), unpack }

/-- Parse a lock (see the module documentation). -/
def Lock.parse (text : String) : Except String Lock := do
  let json ← Json.parse text
  let .ok (.obj entries) := json.getObjVal? "entries" | throw "expected an object `entries`"
  let mut out := {}
  for (key, entry) in entries.toArray do
    unless isSafeName key && !(key.any (· == '/')) do throw s!"unsafe key: {key}"
    out := out.insert key (← parseEntry key entry)
  return { entries := out }

/-- The lock in the file at `path`. -/
def Lock.read (path : System.FilePath) : IO Lock := do
  match Lock.parse (← IO.FS.readFile path) with
  | .ok lock => pure lock
  | .error err => throw <| IO.userError s!"{path}: {err}"

/-- The entry `key`; fails if the lock has none. -/
def Lock.entry (lock : Lock) (key : String) : Except String Entry :=
  match lock.entries[key]? with
  | some entry => .ok entry
  | none => .error s!"no entry `{key}` in the lock"

/-- The URL of file `name` of an entry from `origin`. -/
def Origin.fileUrl (origin : Origin) (name : String) : String :=
  match origin with
  | .huggingface repo revision => HuggingFace.fileUrl repo revision name
  | .url address => address

private def readRecord (record : System.FilePath) : IO (Option String) := do
  if ← record.pathExists then return some (← IO.FS.readFile record) else return none

private def writeRecord (record : System.FilePath) (hash : String) : IO Unit := do
  if let some parent := record.parent then IO.FS.createDirAll parent
  let tmp : System.FilePath := record.toString ++ ".tmp"
  IO.FS.writeFile tmp hash
  IO.FS.rename tmp record

private def removeIfExists (path : System.FilePath) : IO Unit := do
  if ← path.pathExists then IO.FS.removeFile path

/-- The file at `path`, verified against `expected`, with its record at
`record`. A file already there without a matching record is hashed rather
than downloaded again. -/
private def fetchFile (path record staging : System.FilePath) (url : String)
    (headers : Array (String × String)) (expected : String) : IO Unit := do
  if (← readRecord record) == some expected && (← path.pathExists) then return
  removeIfExists record
  if ← path.pathExists then
    if (← Tyr.Sha256.ofFile path.toString) == expected then
      writeRecord record expected
      return
  let done ← Http.download url staging headers
  if done.sha256 != expected then
    IO.FS.removeFile staging
    throw <| IO.userError s!"{url}: sha256 {done.sha256}, lock {expected}"
  if let some parent := path.parent then IO.FS.createDirAll parent
  IO.FS.rename staging path
  writeRecord record expected

/-- Run `jobs` on at most `width` dedicated tasks; fails with the first
failure once every job has finished. -/
private def runAll (width : Nat) (jobs : Array (IO Unit)) : IO Unit := do
  let next ← IO.mkRef 0
  let worker : IO (Array IO.Error) := do
    let mut errors := #[]
    repeat
      let i ← next.modifyGet fun i => (i, i + 1)
      let some job := jobs[i]? | break
      try job catch err => errors := errors.push err
    return errors
  let tasks ← (List.range (max 1 (min width jobs.size))).mapM fun _ => IO.asTask worker .dedicated
  let mut errors := #[]
  for task in tasks do
    errors := errors ++ (← IO.ofExcept task.get)
  if let some err := errors[0]? then throw err

/-- Hold the lock file `<dir>.lock` while running `action`. -/
private def withDirLock {α : Type} (dir : System.FilePath) (action : IO α) : IO α := do
  if let some parent := dir.parent then IO.FS.createDirAll parent
  let handle ← IO.FS.Handle.mk (dir.toString ++ ".lock") .append
  handle.lock
  try action finally handle.unlock

/-- The files of `entry` that `select` keeps from its names, in name order.
`select` must return a nonempty subset of the names it is given. -/
private def selected (entry : Entry) (select : Array String → Array String) :
    Except String (Array File) := do
  let names := select (entry.files.map (·.name))
  if names.isEmpty then throw "the selection is empty"
  let byName : Std.HashMap String File := entry.files.foldl (fun m file => m.insert file.name file) {}
  names.mapM fun name => match byName[name]? with
    | some file => pure file
    | none => throw s!"'{name}' is not a file of the entry"

/-- Make `dir` hold the files of `entry` that `select` keeps (all of them by
default), each with its locked hash; for an entry to unpack, the contents of
those archives. Files are downloaded on up to `width` parallel connections; a
download interrupted earlier continues where it stopped. `token?` is presented
to the hub for a `huggingface` origin and sent nowhere else. -/
def fetch (dir : System.FilePath) (entry : Entry) (select : Array String → Array String := id)
    (width : Nat := 4) (token? : Option String := none) : IO Unit := do
  let files ← IO.ofExcept ((selected entry select).mapError fun err => s!"{dir}: {err}")
  let headers := match entry.origin, token? with
    | .huggingface .., some token => #[HuggingFace.authorization token]
    | _, _ => #[]
  withDirLock dir do
    if !entry.unpack then
      IO.FS.createDirAll dir
      runAll width <| files.map fun file =>
        fetchFile (dir / file.name) (dir / ".verified" / file.name) (dir / ".partial" / file.name)
          (entry.origin.fileUrl file.name) headers file.sha256
      let staging := dir / ".partial"
      if ← staging.pathExists then IO.FS.removeDirAll staging
    else
      let verified ← files.allM fun file => do
        return (← readRecord (dir / ".verified" / file.name)) == some file.sha256
      if verified then return
      -- Archives are kept beside the directory until their contents are in place.
      let archives : System.FilePath := dir.toString ++ ".archives"
      runAll width <| files.map fun file =>
        fetchFile (archives / file.name) (archives / ".verified" / file.name)
          (archives / ".partial" / file.name) (entry.origin.fileUrl file.name) headers file.sha256
      if ← dir.pathExists then IO.FS.removeDirAll dir
      Archive.extract (files.map (archives / ·.name)) dir (strip := 1)
      for file in files do writeRecord (dir / ".verified" / file.name) file.sha256
      IO.FS.removeDirAll archives

/-- Where a program finds a model directory: a directory the caller vouches
for, used as it is, or a lock entry, fetched and verified into a directory
first. -/
inductive Source where
  | dir (path : System.FilePath)
  | locked (lock : System.FilePath) (key : String) (dir : System.FilePath)
  deriving Repr

/-- The directory `source` names, fetching a locked entry first (`token?` as
in `fetch`). -/
def Source.resolve (source : Source) (token? : Option String := none) : IO System.FilePath := do
  match source with
  | .dir path =>
    unless ← path.isDir do throw <| IO.userError s!"not a directory: {path}"
    pure path
  | .locked lockPath key target =>
    let lock ← Lock.read lockPath
    let entry ← IO.ofExcept ((lock.entry key).mapError fun err => s!"{lockPath}: {err}")
    fetch target entry (token? := token?)
    pure target

end Tyr.Fetch
