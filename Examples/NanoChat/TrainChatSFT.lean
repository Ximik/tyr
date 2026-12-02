/-
  Examples/NanoChat/TrainChatSFT.lean

  The `NanoChatSFT` executable: `Examples.NanoChat.ChatSFT` with
  `chat_sft.py`'s command line.
-/
import Examples.NanoChat.ChatSFT

def main (argv : List String) : IO UInt32 := do
  match Examples.NanoChat.ChatSFT.Options.parse argv with
  | .ok o =>
    Examples.NanoChat.ChatSFT.train o
    pure 0
  | .error e =>
    IO.eprintln e
    pure 2
