/-
  Tyr/Lib/Tokenizer/IO.lean

  The `.tiktoken` file of a tokenizer's mergeable ranks: one line per rank in
  increasing order, the base64 of the token's bytes, a space, and the rank
  (tiktoken's `dump_tiktoken_bpe` / `load_tiktoken_bpe`). Special tokens and
  the split are not in the file.
-/
import Tyr.Lib.Tokenizer.Types
import Tyr.Lib.Text.Base64

namespace Tyr.Tokenizer

def ranksToTiktoken (tok : BPETokenizer) : String :=
  let lines := (tok.ranks.toArray.qsort (fun a b => a.2 < b.2)).map fun (bytes, rank) =>
    s!"{Text.Base64.encode bytes} {rank}\n"
  String.join lines.toList

/-- The `(bytes, rank)` lines of a `.tiktoken` text, blank lines skipped. -/
def ranksOfTiktoken? (text : String) : Except String (Array (ByteArray × UInt32)) :=
  (text.splitOn "\n").toArray.filterMap (fun l => if l.isEmpty then none else some l) |>.mapM fun line => do
    let parts := (line.splitOn " ").filter (!·.isEmpty)
    match parts with
    | [token, rank] =>
      let some r := rank.toNat? | throw s!"bad rank in line '{line}'"
      if r ≥ 2 ^ 32 then throw s!"rank {r} exceeds 32 bits"
      pure (← Text.Base64.decode? token, r.toUInt32)
    | _ => throw s!"expected '<base64> <rank>', got '{line}'"

def saveTiktoken (tok : BPETokenizer) (path : System.FilePath) : IO Unit :=
  IO.FS.writeFile path (ranksToTiktoken tok)

/-- The tokenizer of a `.tiktoken` file with `specials` after its ranks. -/
def loadTiktoken (path : System.FilePath) (specials : Array String) (maxDigits : PosNat) :
    IO BPETokenizer := do
  let ranks ← IO.ofExcept (ranksOfTiktoken? (← IO.FS.readFile path))
  IO.ofExcept (BPETokenizer.ofRanks? ranks specials maxDigits)

end Tyr.Tokenizer
