import Tyr.Model.Qwen35.Tokenizer

namespace Tyr.Qwen35.Qwen36.Tokenizer

open Tyr.Tokenizer

/--
Qwen3.6-35B-A3B currently uses the same tokenizer artifacts and chat-template
shape as the shared Qwen3.5 family in Tyr, so re-export that surface under a
Qwen3.6-specific namespace for downstream users.
-/
abbrev QwenTokenizer := Tyr.Qwen35.Tokenizer.QwenTokenizer

abbrev loadTokenizer := Tyr.Qwen35.Tokenizer.loadTokenizer
abbrev encodeText := Tyr.Qwen35.Tokenizer.encodeText
abbrev decodeText := Tyr.Qwen35.Tokenizer.decodeText
abbrev decodeOne := Tyr.Qwen35.Tokenizer.decodeOne

abbrev chatTemplate := Tyr.Qwen35.Tokenizer.chatTemplate
abbrev chatTemplateThinking := Tyr.Qwen35.Tokenizer.chatTemplateThinking
abbrev userPrefix := Tyr.Qwen35.Tokenizer.userPrefix
abbrev assistantGenerationSuffix := Tyr.Qwen35.Tokenizer.assistantGenerationSuffix
abbrev assistantGenerationSuffixThinking := Tyr.Qwen35.Tokenizer.assistantGenerationSuffixThinking

end Tyr.Qwen35.Qwen36.Tokenizer
