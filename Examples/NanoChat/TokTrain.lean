/-
  Examples/NanoChat/TokTrain.lean

  The `NanoChatTokTrain` executable: `scripts/tok_train.py`. Trains the
  tokenizer on the training shards' documents and writes
  `<base>/tokenizer/tokenizer.tiktoken` and `token_bytes.safetensors`.
-/
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Examples.NanoChat.Tokenizer
import Tyr.Lib.Tokenizer.TokenBytes
import Tyr.IO.Parquet

namespace Examples.NanoChat.TokTrain

open Tyr Tyr.Tokenizer Examples.NanoChat

/-- The training shards' documents, row group by row group, until their
characters (each cut to `docCap`) exceed `maxChars`. -/
def documents (base : System.FilePath) (a : Tokenizer.TrainArgs) : IO (Array String) := do
  let files := Data.splitFiles (← Tyr.Parquet.listFiles (Data.dataDir base)) .train
  let mut docs := #[]
  let mut chars := 0
  for path in files do
    let groups := (← Tyr.Parquet.getParquetMetadata path.toString).numRowGroups
    for g in [:groups] do
      let batch := (← Tyr.Parquet.readRowGroup path g "text").documents
      docs := docs ++ batch
      chars := batch.foldl (fun c d => c + min d.length a.docCap) chars
      if chars > a.maxChars then return docs
  return docs

def testText : String := "Hello world! This is a test.
Numbers: 123, 4567, 89
Contractions: I'm, you're, it's
Special chars: @#$%^&*()
Unicode: 你好世界 🌍"

def run (a : Tokenizer.TrainArgs) : IO Unit := do
  IO.println s!"max_chars: {a.maxChars}\ndoc_cap: {a.docCap}\nvocab_size: {a.vocabSize}"
  let base ← Data.baseDir
  let texts := Tokenizer.trainingTexts a (← documents base a)
  let t0 ← IO.monoMsNow
  let tok ← IO.ofExcept (Tokenizer.train texts a.vocabSize)
  IO.println s!"Training time: {((← IO.monoMsNow) - t0).toFloat / 1000.0}s"
  let dir := base / "tokenizer"
  IO.FS.createDirAll dir
  saveTiktoken tok (dir / "tokenizer.tiktoken")
  if (← IO.ofExcept (decode? tok (encode tok testText))) != testText then
    throw <| IO.userError "the tokenizer does not decode its encoding of the test text"
  (← IO.ofExcept (TokenBytes.ofTokenizer tok)).save (dir / "token_bytes.safetensors")
  IO.println s!"Saved the tokenizer to {dir}"

end Examples.NanoChat.TokTrain

def main (argv : List String) : IO UInt32 := do
  let parsed : Except String Examples.NanoChat.Tokenizer.TrainArgs := do
    let a ← Examples.NanoChat.Cli.parse argv ["max-chars", "doc-cap", "vocab-size"]
    pure { maxChars := ← a.nat "max-chars" 2_000_000_000, docCap := ← a.nat "doc-cap" 10_000
           vocabSize := ← a.nat "vocab-size" 32768 }
  match parsed with
  | .ok a =>
    Examples.NanoChat.TokTrain.run a
    pure 0
  | .error e =>
    IO.eprintln e
    pure 2
