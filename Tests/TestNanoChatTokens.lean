import LeanTest
import Tyr.Lib.Tokenizer
import Tyr.Lib.Tokenizer.ByteLevelBPE

open Tyr.Tokenizer
open Tyr

@[test]
def testQwen3VocabIdBeyondTokenIdsRejected : IO Unit := IO.FS.withTempDir fun dir => do
  IO.FS.writeFile (dir / "tokenizer_config.json") "{}"
  IO.FS.writeFile (dir / "tokenizer.json")
    "{\"model\": {\"vocab\": {\"a\": 4294967296}, \"merges\": []}}"
  let rejected ←
    try
      let _ ← Tyr.Tokenizer.ByteLevelBPETokenizer.load dir.toString
      pure false
    catch e => pure ((toString e).contains "UInt32")
  LeanTest.assertTrue rejected "a vocab id beyond UInt32 is rejected instead of wrapping"
