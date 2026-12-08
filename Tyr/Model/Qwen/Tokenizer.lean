/-
  Tyr/Model/Qwen/Tokenizer.lean

  Qwen3 chat templates over the byte-level BPE tokenizer.
-/
import Tyr.Lib.Tokenizer.ByteLevelBPE

namespace Tyr.Qwen.Tokenizer

open Tyr.Tokenizer

/-- Chat template for Qwen3 (single user message, add_generation_prompt=true, enable_thinking=false). -/
def chatTemplate (prompt : String) : String :=
  "<|im_start|>user\n" ++ prompt ++ "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

/-- Qwen3-TTS assistant text wrapper used for synthesis input IDs. -/
def ttsAssistantText (text : String) : String :=
  "<|im_start|>assistant\n" ++ text ++ "<|im_end|>\n<|im_start|>assistant\n"

/-- The first `maxLen` tokens of the prompt in the Qwen3 chat template, filled to
`maxLen` with the pad token, and their attention mask; fails when a shorter
prompt needs a pad token the tokenizer lacks. -/
def encodePrompt? (tok : ByteLevelBPETokenizer) (prompt : String) (maxLen : Nat := 512)
    : Except String (Array UInt32 × Array UInt32) := do
  let tokens := (tok.encodeText (chatTemplate prompt)).take maxLen
  let fill := maxLen - tokens.size
  if fill = 0 then return (tokens, Array.replicate tokens.size 1)
  let some pad := tok.padToken
    | throw s!"the tokenizer has no pad token to fill a prompt of {tokens.size} tokens to {maxLen}"
  pure (tokens ++ Array.replicate fill pad, Array.replicate tokens.size 1 ++ Array.replicate fill 0)

end Tyr.Qwen.Tokenizer
