import Tyr.IO.Fetch

/-! `Fetch [--lock <file>] <key> [<dir>]`: fetch the entry `key` of the lock
into `<dir>` and verify it. The lock defaults to `weights.lock.json`, the
directory to `output/cache/weights/<key>`. -/

open Tyr

def main (argv : List String) : IO UInt32 := do
  let (lock, rest) := match argv with
    | "--lock" :: file :: rest => ((file : System.FilePath), rest)
    | rest => ("weights.lock.json", rest)
  let (key, dir) ← match rest with
    | [key] => pure (key, (s!"output/cache/weights/{key}" : System.FilePath))
    | [key, dir] => pure (key, (dir : System.FilePath))
    | _ => IO.eprintln "usage: Fetch [--lock <file>] <key> [<dir>]"; return 2
  let entry ← match (← Fetch.Lock.read lock).entry key with
    | .ok entry => pure entry
    | .error err => IO.eprintln s!"{lock}: {err}"; return 1
  let log : Log.Handlers := { onInfo := IO.eprintln, onWarn := IO.eprintln, onError := IO.eprintln }
  Fetch.fetch dir entry (log := log)
  return 0
