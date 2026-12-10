/-
  Tyr/Model/KittenTTS/ConfigIO.lean

  The phoneme vocabulary of a Kokoro / KittenTTS `config.json`.
-/
import Tyr.Model.KittenTTS.Config
import Tyr.IO.ConfigJson

namespace Tyr.KittenTTS

open Lean ConfigJson

abbrev VocabMap := Std.HashMap Char UInt64

/-- Phoneme vocabulary from `config.json`: single-character keys mapped to ids below `nToken`. -/
def loadVocabFromFile (path : System.FilePath) (nToken : Nat) : IO VocabMap := do
  let root ← parseFile path
  let entries ← IO.ofExcept do
    let some (.obj kvs) ← member? root "vocab"
      | throw s!"Missing or invalid vocab object in {path}"
    kvs.foldlM (init := ({} : VocabMap)) fun vocab key value => do
      let [c] := key.toList
        | throw s!"Invalid vocab key \"{key}\" in {path}: expected one character"
      let id ← match (fromJson? value : Except String Nat) with
        | .ok id => pure id
        | .error err => throw s!"Invalid vocab id for \"{key}\" in {path}: {err}"
      unless id < nToken do
        throw s!"Vocab id {id} for \"{key}\" in {path} is outside the embedding table (n_token={nToken})"
      pure (vocab.insert c id.toUInt64)
  pure entries

def loadVocabFromPretrainedDir (modelDir : System.FilePath) (nToken : Nat) : IO VocabMap :=
  loadVocabFromFile (modelDir / "config.json") nToken

end Tyr.KittenTTS
