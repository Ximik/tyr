/-
  Examples/NanoChat/Data.lean

  nanochat's pretraining data (`nanochat/dataset.py`, `nanochat/dataloader.py`):
  parquet shards in `<base>/base_data_climbmix`, the last one for validation,
  read as BOS-aligned best-fit rows.
-/
import Tyr.Lib.Data.Loader
import Tyr.Lib.Tokenizer
import Tyr.IO.Path
import Tyr.IO.Parquet

namespace Examples.NanoChat.Data

open Tyr Tyr.Data.Loader

/-- `get_base_dir`: `NANOCHAT_BASE_DIR`, or `~/.cache/nanochat`. -/
def baseDir : IO System.FilePath := do
  match ← IO.getEnv "NANOCHAT_BASE_DIR" with
  | some dir => pure dir
  | none => pure ((← Tyr.Path.expandHome "~/.cache") / "nanochat")

def dataDir (base : System.FilePath) : System.FilePath := base / "base_data_climbmix"

/-- The lock of the datasets NanoChat downloads. -/
def dataLock : System.FilePath := "data.lock.json"

inductive Split where
  | train
  | val
  deriving Repr, BEq

/-- All shards but the last for training, the last for validation. -/
def splitFiles {α : Type} (files : Array α) : Split → Array α
  | .train => files.extract 0 (files.size - 1)
  | .val => files.extract (files.size - 1) files.size

/-- `tokenizing_distributed_data_loader_with_state_bos_bestfit` on rank `rank`
of `world`: documents in batches of 128 encoded with BOS first, a buffer of
1000 documents. -/
def loader (base : System.FilePath) (tok : Tokenizer.BPETokenizer) (split : Split) (rank : Nat) (world : PosNat)
    (resumeAfter : Option DocumentPosition := none) : IO BestFit := do
  let files := splitFiles (← Tyr.Parquet.listFiles (dataDir base)) split
  if files.isEmpty then
    throw <| IO.userError s!"no {reprStr split} parquet files in {dataDir base}"
  let some bos := tok.specialId? "<|bos|>" | throw <| IO.userError "the tokenizer has no <|bos|>"
  pure { stream := DocumentStream.new (files.map (·.toString)) rank world ⟨128, by decide⟩ resumeAfter
         encode := Tokenizer.encode tok, bos, bufferSize := ⟨1000, by decide⟩ }

/-- `rows` training rows: inputs are all tokens but the last, targets all but the first. -/
def batch (b : BestFit) (rows seqLen : Nat) :
    IO (Array (Array UInt32) × Array (Array UInt32) × DocumentPosition × BestFit) := do
  let (rs, pos, b) ← b.rows rows (seqLen + 1)
  pure (rs.map (·.extract 0 seqLen), rs.map (·.extract 1 (seqLen + 1)), pos, b)

end Examples.NanoChat.Data
