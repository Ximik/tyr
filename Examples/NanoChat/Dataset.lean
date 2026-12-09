/-
  Examples/NanoChat/Dataset.lean

  The `NanoChatDataset` executable: `nanochat/dataset.py`'s download of the
  pretraining shards of `karpathy/climbmix-400b-shuffle` into
  `<base>/base_data_climbmix/`, pinned by the entry `climbmix-400b-shuffle` of
  `data.lock.json`: the first `-n` training shards and always the last,
  validation shard, by `-w` parallel connections. A shard already verified is
  skipped.
-/
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Tyr.IO.Fetch

namespace Examples.NanoChat.Dataset

/-- The first `numFiles` shard names (all, if `none`) and the last one, the
validation shard; the names are the entry's, in order. -/
def shards (numFiles : Option Nat) (names : Array String) : Array String :=
  match numFiles with
  | none => names
  | some n => (names.extract 0 (min n (names.size - 1))).push (names.back?.getD "")

def download (numFiles : Option Nat) (workers : Nat) : IO Unit := do
  let dir := Data.dataDir (← Data.baseDir)
  let lock ← Tyr.Fetch.Lock.read Data.dataLock
  let entry ← IO.ofExcept (lock.entry "climbmix-400b-shuffle")
  IO.println s!"Target directory: {dir}"
  Tyr.Fetch.fetch dir entry (shards numFiles) (width := max workers 1)
    (token? := ← Tyr.HuggingFace.envToken)
  IO.println s!"Done: {(shards numFiles (entry.files.map (·.name))).size} shards in {dir}"

end Examples.NanoChat.Dataset

def main (argv : List String) : IO UInt32 := do
  let parsed : Except String (Option Nat × Nat) := do
    let a ← Examples.NanoChat.Cli.parse argv ["num-files", "num-workers"] [("-n", "num-files"), ("-w", "num-workers")]
    let n ← a.int "num-files" (-1)
    pure (if n ≥ 0 then some n.toNat else none, ← a.nat "num-workers" 4)
  match parsed with
  | .ok (n, w) =>
    Examples.NanoChat.Dataset.download n w
    pure 0
  | .error e =>
    IO.eprintln e
    pure 2
