/-
  Examples/NanoChat/TrainNanoChat.lean

  The `TrainNanoChat` executable: `Examples.NanoChat.BaseTrainRun` with
  `base_train.py`'s command line.
-/
import Examples.NanoChat.BaseTrainRun

def main (argv : List String) : IO UInt32 := do
  match Examples.NanoChat.BaseTrainRun.Options.parse argv with
  | .ok o =>
    Examples.NanoChat.BaseTrainRun.train o
    pure 0
  | .error e =>
    IO.eprintln e
    pure 2
