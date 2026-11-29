import Tyr.Lib.Tokenizer.ByteLevelBPE

namespace Tyr.Qwen35.Tokenizer

open Tyr.Tokenizer

/--
Qwen3.5 uses the same HuggingFace `tokenizer.json` model format as Qwen3 in the
current checkpoints we support, so reuse the full tokenizer loader/codec and
specialize only the chat template surface here.
-/
abbrev QwenTokenizer := Tyr.Tokenizer.ByteLevelBPETokenizer

abbrev loadTokenizer := Tyr.Tokenizer.ByteLevelBPETokenizer.load
abbrev encodeText := Tyr.Tokenizer.ByteLevelBPETokenizer.encodeText
abbrev decodeText := Tyr.Tokenizer.ByteLevelBPETokenizer.decodeText
abbrev decodeOne := Tyr.Tokenizer.ByteLevelBPETokenizer.decodeOne

/-- Qwen3.5 generation prompt for a single user turn with `enable_thinking=false`,
    which is the default branch in the HF tokenizer template when no explicit
    thinking flag is provided. -/
def chatTemplate (prompt : String) : String :=
  "<|im_start|>user\n" ++ prompt ++ "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

/-- Qwen3.5 generation prompt with `enable_thinking=true`. -/
def chatTemplateThinking (prompt : String) : String :=
  "<|im_start|>user\n" ++ prompt ++ "<|im_end|>\n<|im_start|>assistant\n<think>\n"

/-- Prefix up to the start of user content. Useful when injecting multimodal
    placeholders into the user turn before closing it. -/
def userPrefix : String :=
  "<|im_start|>user\n"

/-- Suffix from the end of user content into the assistant generation prompt. -/
def assistantGenerationSuffix : String :=
  "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

/-- Thinking-enabled assistant suffix from the end of user content into the
    assistant generation prompt. -/
def assistantGenerationSuffixThinking : String :=
  "<|im_end|>\n<|im_start|>assistant\n<think>\n"

end Tyr.Qwen35.Tokenizer
