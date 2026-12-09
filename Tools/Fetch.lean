import Tyr.IO.Fetch

/-! `Fetch [--lock <file>] <key> [<dir>]`: fetch the entry `key` of the lock
into `<dir>` and verify it. The lock defaults to `weights.lock.json`, the
directory to `output/cache/weights/<key>`. The hub is given the token in
`HF_TOKEN`, if it is set. -/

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
  Fetch.fetch dir entry (token? := ← HuggingFace.envToken)
  return 0
