/-
  Examples/Parity/NanoChatTokenizer.lean

  Parity probe for `tests/suites/parity/tests/nanochat_tokenizer.py`. The request gives the
  training `texts`, `vocab_size`, strings to `encode` and id lists to `decode`;
  `--weights` holds the reference's `tokenizer.tiktoken`. The result holds the
  ranks tyr trains (as `.tiktoken` lines), and the encodings, decodings,
  special ids, vocabulary size and token byte counts of the reference's
  tokenizer as tyr loads it.
-/
import Examples.Parity.Common
import Examples.NanoChat.Tokenizer

namespace Examples.Parity.NanoChatTokenizer

open Lean Tyr Tyr.Tokenizer Examples.NanoChat

structure Request where
  texts : Array String
  vocab_size : Nat
  encode : Array String
  decode : Array (Array Nat)
  deriving FromJson

def probe (args : Args) (_ : Device) (json : Json) : IO Output := do
  let request : Request ← IO.ofExcept (fromJson? json)
  let trained ← IO.ofExcept (Tokenizer.train request.texts request.vocab_size)
  let lines := (ranksToTiktoken trained).splitOn "\n" |>.filter (!·.isEmpty)
  let tok ← Tokenizer.load (args.weights / "tokenizer.tiktoken")
  let decoded ← request.decode.mapM fun ids => IO.ofExcept (decode? tok (ids.map (·.toUInt32)))
  let specialIds ← Tokenizer.specialTokens.mapM fun s =>
    match tok.specialId? s with
    | some id => pure id
    | none => throw <| IO.userError s!"no special token {s}"
  let specialTexts ← specialIds.mapM fun id => IO.ofExcept (decode? tok #[id])
  let tokenBytes ← IO.ofExcept (TokenBytes.ofTokenizer tok)
  let counts := tokenBytes.bytes.toInt64.toUInt64Array
  pure { json := Json.mkObj [
    ("ranks", toJson lines),
    ("encoded", toJson (request.encode.map fun t => (encode tok t).map (·.toNat))),
    ("decoded", toJson (decoded ++ specialTexts)),
    ("special_ids", toJson (specialIds.map (·.toNat))),
    ("vocab_size", toJson #[tok.vocabSize]),
    ("token_bytes", toJson (counts.map (·.toNat)))] }

end Examples.Parity.NanoChatTokenizer

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatTokenizer.probe
