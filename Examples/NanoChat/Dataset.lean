/-
  Examples/NanoChat/Dataset.lean

  The `NanoChatDataset` executable: `nanochat/dataset.py`'s download of the
  pretraining shards `shard_00000.parquet`, … of
  `karpathy/climbmix-400b-shuffle` into `<base>/base_data_climbmix/`: the
  first `-n` training shards and always the last, validation shard, by `-w`
  parallel workers. A shard already on disk is skipped.
-/
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Tyr.IO.Download

namespace Examples.NanoChat.Dataset

def baseUrl : String := "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main"

/-- The index of the last shard, the validation shard. -/
def maxShard : Nat := 6542

def shardName (i : Nat) : String :=
  let s := toString i
  "shard_" ++ "".pushn '0' (5 - s.length) ++ s ++ ".parquet"

def download (numFiles : Option Nat) (workers : Nat) : IO Unit := do
  let dir := Data.dataDir (← Data.baseDir)
  IO.FS.createDirAll dir
  let ids := (Array.range (min (numFiles.getD maxShard) maxShard)).push maxShard
  IO.println s!"Downloading {ids.size} shards using {workers} workers..."
  IO.println s!"Target directory: {dir}"
  let next ← IO.mkRef 0
  let ok ← IO.mkRef 0
  let worker : IO Unit := do
    repeat
      let i ← next.modifyGet fun i => (i, i + 1)
      let some id := ids[i]? | break
      if ← Tyr.Download.downloadWithRetry s!"{baseUrl}/{shardName id}" (dir / shardName id).toString 5 then
        ok.modify (· + 1)
  let tasks ← (List.range (max workers 1)).mapM fun _ => IO.asTask worker .dedicated
  for t in tasks do
    let _ ← IO.ofExcept t.get
  IO.println s!"Done! Downloaded: {← ok.get}/{ids.size} shards to {dir}"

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
