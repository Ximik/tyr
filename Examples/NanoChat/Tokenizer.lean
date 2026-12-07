/-
  Examples/NanoChat/Tokenizer.lean

  nanochat's tokenizer (`nanochat/tokenizer.py`): tiktoken-style BPE trained as
  rustbpe does, pieces split with digit runs of at most two, and its special
  tokens after the mergeable ranks. Training follows `scripts/tok_train.py`.
-/
import Tyr.Lib.Tokenizer
import Tyr.Lib.Data.Task

namespace Examples.NanoChat.Tokenizer

open Tyr Tyr.Tokenizer

/-- `SPECIAL_TOKENS`, in order. -/
def specialTokens : Array String := #[
  "<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>",
  "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>"]

/-- `SPLIT_PATTERN` takes digit runs of one or two. -/
def maxDigits : PosNat := ⟨2, by decide⟩

/-- The arguments of `tok_train.py`. -/
structure TrainArgs where
  maxChars : Nat := 2_000_000_000
  docCap : Nat := 10_000
  vocabSize : Nat := 32768

/-- The documents `tok_train.py`'s `text_iterator` yields from `docs`: each cut
to `docCap` characters, stopping after the one that brings the total over
`maxChars`. -/
def trainingTexts (a : TrainArgs) (docs : Array String) : Array String := Id.run do
  let mut out := #[]
  let mut chars := 0
  for doc in docs do
    let text := if doc.length > a.docCap then String.ofList (doc.toList.take a.docCap) else doc
    chars := chars + text.length
    out := out.push text
    if chars > a.maxChars then break
  out

/-- `RustBPETokenizer.train_from_iterator`: `vocabSize` counts the special
tokens. -/
def train (texts : Array String) (vocabSize : Nat) : Except String BPETokenizer := do
  if vocabSize < byteTokenCount + specialTokens.size then
    throw s!"vocab size {vocabSize} leaves fewer than {byteTokenCount} mergeable tokens"
  if vocabSize > UInt32.size then
    throw s!"vocab size {vocabSize} exceeds 32-bit token ids"
  let counts := texts.foldl (fun c t => c.add t maxDigits) {}
  let merges := trainMerges counts (vocabSize - specialTokens.size - byteTokenCount)
  pure (BPETokenizer.ofRanks (← mergeableRanks? merges) specialTokens maxDigits)

def load (path : System.FilePath) : IO BPETokenizer :=
  loadTiktoken path specialTokens maxDigits

/-- The ids of the chat format's special tokens. -/
def chatTokens (tok : BPETokenizer) : Except String Tyr.Data.Task.ChatTokens := do
  let get (name : String) : Except String UInt32 :=
    match tok.specialId? name with
    | some id => pure id
    | none => throw s!"the tokenizer has no {name}"
  pure { bos := ← get "<|bos|>", userStart := ← get "<|user_start|>", userEnd := ← get "<|user_end|>"
         assistantStart := ← get "<|assistant_start|>", assistantEnd := ← get "<|assistant_end|>"
         pythonStart := ← get "<|python_start|>", pythonEnd := ← get "<|python_end|>"
         outputStart := ← get "<|output_start|>", outputEnd := ← get "<|output_end|>" }

end Examples.NanoChat.Tokenizer
