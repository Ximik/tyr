/-
  Tyr/IO/Download.lean

  Download utilities with retry and caching for data files.

  Based on nanochat's download patterns:
  - Exponential backoff retry for unreliable connections
  - File caching to avoid re-downloads
  - ZIP extraction for evaluation bundles
  - Progress tracking for long downloads
-/
import Tyr.IO.Log
import Tyr.IO.Path
import Lean.Data.Json
open Tyr.Path

namespace Tyr.Download

open Tyr.Log

/-! ## Path Utilities -/

/-- Ensure a directory exists -/
def ensureDir (path : String) : IO Unit := do
  let expandedPath ← expandHome path
  IO.FS.createDirAll ⟨expandedPath⟩

/-! ## Download Operations -/

/-- Download a file with exponential backoff retry.
    Returns true if successful, false otherwise. -/
def downloadWithRetry (url : String) (dest : String) (maxRetries : Nat := 5)
    (initialBackoffMs : Nat := 1000) (log : Handlers := {}) : IO Bool := do
  let expandedDest ← expandHome dest

  -- Check if file already exists
  if ← System.FilePath.pathExists expandedDest then
    log.onInfo s!"  [cached] {expandedDest}"
    return true

  -- Ensure parent directory exists
  let parentDir := System.FilePath.parent ⟨expandedDest⟩
  match parentDir with
  | some p => IO.FS.createDirAll p
  | none => pure ()

  log.onInfo s!"  Downloading: {url}"

  for attempt in [1:maxRetries+1] do
    let tempPath := s!"{expandedDest}.tmp"

    -- Use curl for download
    let result ← IO.Process.output {
      cmd := "curl"
      args := #["-fsSL", "-o", tempPath, url]
    }

    if result.exitCode == 0 then
      -- Move temp file to final location
      IO.FS.rename ⟨tempPath⟩ ⟨expandedDest⟩
      log.onInfo s!"  Downloaded: {expandedDest}"
      return true
    else
      log.onWarn s!"  Attempt {attempt}/{maxRetries} failed: {result.stderr}"

      -- Clean up temp file
      if ← System.FilePath.pathExists tempPath then
        IO.FS.removeFile ⟨tempPath⟩

      if attempt < maxRetries then
        -- Exponential backoff: 2^attempt * initialBackoff
        let waitTime := (2 ^ attempt) * initialBackoffMs
        log.onInfo s!"  Waiting {waitTime / 1000} seconds before retry..."
        IO.sleep waitTime.toUInt32

  log.onError s!"  Failed to download after {maxRetries} attempts: {url}"
  return false

/-- Download and extract a ZIP file.
    Returns path to extracted directory. The directory appears only once it
    is complete: one process extracts beside it and renames, while others
    holding `<destDir>.lock` wait. -/
def downloadAndExtractZip (url : String) (destDir : String) (maxRetries : Nat := 5)
    (log : Handlers := {}) : IO String := do
  let expandedDestDir ← expandHome destDir
  let zipPath := s!"{expandedDestDir}.zip"
  let partialDir := s!"{expandedDestDir}.partial"

  if ← System.FilePath.pathExists expandedDestDir then
    log.onInfo s!"  [cached] Extracted directory: {expandedDestDir}"
    return expandedDestDir

  if let some parent := (System.FilePath.mk expandedDestDir).parent then IO.FS.createDirAll parent
  let lock ← IO.FS.Handle.mk s!"{expandedDestDir}.lock" .append
  lock.lock
  try
    if !(← System.FilePath.pathExists expandedDestDir) then
      let success ← downloadWithRetry url zipPath maxRetries 1000 log
      if !success then
        throw $ IO.userError s!"Failed to download: {url}"

      if ← System.FilePath.pathExists partialDir then IO.FS.removeDirAll partialDir
      IO.FS.createDirAll ⟨partialDir⟩

      log.onInfo s!"  Extracting to {expandedDestDir}..."
      let result ← IO.Process.output {
        cmd := "unzip"
        args := #["-q", "-o", zipPath, "-d", partialDir]
      }

      if result.exitCode != 0 then
        throw $ IO.userError s!"Failed to extract ZIP: {result.stderr}"

      IO.FS.rename partialDir expandedDestDir
      IO.FS.removeFile ⟨zipPath⟩
      log.onInfo s!"  Extracted: {expandedDestDir}"
  finally
    lock.unlock
  return expandedDestDir

/-! ## CORE Evaluation Bundle -/

/-- Ensure CORE evaluation bundle is downloaded and extracted.
    Returns path to the extracted eval_bundle directory. -/
def ensureCOREData (cacheDir : String := "~/.cache/nanochat") (log : Handlers := {}) : IO String := do
  let expandedCacheDir ← expandHome cacheDir
  let evalBundleDir := s!"{expandedCacheDir}/eval_bundle"
  let evalBundleUrl := "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"

  let resolveBundleRoot (rootDir : String) : IO String := do
    let directDataDir := s!"{rootDir}/eval_data"
    if ← System.FilePath.pathExists directDataDir then
      return rootDir
    let nestedRoot := s!"{rootDir}/eval_bundle"
    let nestedDataDir := s!"{nestedRoot}/eval_data"
    if ← System.FilePath.pathExists nestedDataDir then
      return nestedRoot
    return rootDir

  -- Check if already exists
  if ← System.FilePath.pathExists evalBundleDir then
    return (← resolveBundleRoot evalBundleDir)

  log.onInfo "Downloading CORE evaluation bundle..."
  let extractedRoot ← downloadAndExtractZip evalBundleUrl evalBundleDir 5 log

  return (← resolveBundleRoot extractedRoot)

/-! ## Hugging Face datasets -/

/-- The text at `url`. -/
def fetchText (url : String) : IO String := do
  let out ← IO.Process.output { cmd := "curl", args := #["-fsSL", url] }
  if out.exitCode != 0 then throw <| IO.userError s!"fetching {url}: {out.stderr}"
  pure out.stdout

/-- The parquet export of split `split` of subset `subset` of the hub dataset
`repoId`, downloaded once into `dir`: the shards listed by the hub's parquet
API as `00000.parquet`, … and `manifest.json` naming them, written last. One
process downloads while others holding `manifest.json.lock` wait. -/
def ensureHubParquet (dir : System.FilePath) (repoId subset split : String) (log : Handlers := {}) :
    IO (Array System.FilePath) := do
  let manifest := dir / "manifest.json"
  if !(← manifest.pathExists) then
    IO.FS.createDirAll dir
    let lock ← IO.FS.Handle.mk (dir / "manifest.json.lock") .append
    lock.lock
    try
      if !(← manifest.pathExists) then
        let listing ← fetchText s!"https://huggingface.co/api/datasets/{repoId}/parquet/{subset}/{split}"
        let urls ← IO.ofExcept ((Lean.Json.parse listing).bind (Lean.fromJson? (α := Array String)))
        let mut names : Array String := #[]
        for h : i in [:urls.size] do
          let s := toString i
          let name := "".pushn '0' (5 - s.length) ++ s ++ ".parquet"
          if !(← downloadWithRetry urls[i] (dir / name).toString (log := log)) then
            throw <| IO.userError s!"downloading {urls[i]} failed"
          names := names.push name
        IO.FS.writeFile manifest (Lean.toJson names).compress
    finally
      lock.unlock
  let names ← IO.ofExcept ((Lean.Json.parse (← IO.FS.readFile manifest)).bind (Lean.fromJson? (α := Array String)))
  pure (names.map fun (n : String) => dir / n)

end Tyr.Download
