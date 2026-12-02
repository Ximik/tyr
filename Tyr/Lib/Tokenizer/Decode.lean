/-
  Tyr/Lib/Tokenizer/Decode.lean

  Token ids back to bytes and text; invalid UTF-8 becomes U+FFFD.
-/
import Tyr.Lib.Tokenizer.Types
import Tyr.Lib.Text.Utf8

namespace Tyr.Tokenizer

/-- The bytes of each token in turn; an id that is no token is an error. -/
def decodeBytes? (tok : BPETokenizer) (ids : Array UInt32) : Except String ByteArray :=
  ids.foldlM (init := ByteArray.empty) fun bytes id =>
    match tok.getTokenBytes id with
    | some b => .ok (bytes ++ b)
    | none => .error s!"token id {id} is not in the vocabulary"

def decode? (tok : BPETokenizer) (ids : Array UInt32) : Except String String :=
  Text.Utf8.decodeLossy <$> decodeBytes? tok ids

end Tyr.Tokenizer
