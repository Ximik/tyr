/-
  Examples/NanoChat/RunBaseEval.lean

  The `NanoChatBaseEval` executable: `Examples.NanoChat.BaseEval` with
  `base_eval.py`'s command line.
-/
import Examples.NanoChat.BaseEval

def main (argv : List String) : IO UInt32 := do
  match Examples.NanoChat.BaseEval.Options.parse argv with
  | .ok o =>
    Examples.NanoChat.BaseEval.run o
    pure 0
  | .error e =>
    IO.eprintln e
    pure 2
