/-
  Examples/NanoChat/TrainChatRL.lean

  The `NanoChatRL` executable: `Examples.NanoChat.ChatRL` with
  `chat_rl.py`'s command line.
-/
import Examples.NanoChat.ChatRL

def main (argv : List String) : IO UInt32 := do
  match Examples.NanoChat.ChatRL.Options.parse argv with
  | .ok o =>
    Examples.NanoChat.ChatRL.train o
    pure 0
  | .error e =>
    IO.eprintln e
    pure 2
