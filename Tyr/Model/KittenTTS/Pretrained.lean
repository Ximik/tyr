import Tyr.IO.SafeTensors.Schema
import Tyr.IO.SafeTensors.Source
/-
  Tyr/Model/KittenTTS/Pretrained.lean

  Load KittenTTS-compatible Kokoro checkpoints in safetensors from a model
  directory.
-/
import Tyr.Model.KittenTTS.ConfigIO
import Tyr.Model.KittenTTS.Weights
import Tyr.IO.Log
import Tyr.IO.Path
open Tyr.Path

namespace Tyr.KittenTTS.Pretrained

/-- The voice file `voice` names: a path ending in `.safetensors`, relative to
`modelDir` unless absolute or under `~`, or else `voices/<voice>.safetensors`
in `modelDir`. -/
def voicePath (modelDir voice : String) : IO String := do
  let normalized :=
    if voice.endsWith ".safetensors" then voice else s!"voices/{voice}.safetensors"
  let path :=
    if normalized.startsWith "/" || normalized.startsWith "~" then normalized
    else s!"{modelDir}/{normalized}"
  let path ← expandHome path
  unless ← System.FilePath.pathExists path do
    throw <| IO.userError s!"voice file not found: {path}"
  pure path

end Tyr.KittenTTS.Pretrained

namespace Tyr.KittenTTS

variable {device : Device}

open Tyr.Log

structure PretrainedBundle where
  cfg : KittenTTSConfig
  device : Device
  model : Model (device := device) cfg
  vocab : VocabMap
  modelDir : String

private def encodePhonemeIds (vocab : VocabMap) (phonemes : String) : Array UInt64 :=
  Id.run do
    let mut ids : Array UInt64 := #[0]
    for c in phonemes.toList do
      match vocab[c]? with
      | some id => ids := ids.push id
      | none => pure ()
    ids := ids.push 0
    ids

private def voiceIndexOfPhonemeCount (phonemeCount : Nat) : Nat :=
  min 509 <| if phonemeCount == 0 then 0 else phonemeCount - 1

namespace PretrainedBundle

def inputIdsFromPhonemes (bundle : PretrainedBundle) (phonemes : String) : Array UInt64 :=
  encodePhonemeIds bundle.vocab phonemes

def loadVoiceStyle (bundle : PretrainedBundle) (voice : String) (phonemeCount : Nat)
    : IO (Tensor { shape := #[1, KittenTTSConfig.fullStyleDim bundle.cfg], dtype := .Float32, device := bundle.device }) := do
  let voicePath ← Pretrained.voicePath bundle.modelDir voice
  let table : Tensor { shape := #[510, 1, KittenTTSConfig.fullStyleDim bundle.cfg], dtype := .Float32, device := bundle.device } ←
    (← SafeTensors.Source.open voicePath).loadAs "voice" ⟨#[510, 1, KittenTTSConfig.fullStyleDim bundle.cfg], .Float32⟩ bundle.device
  let idx := voiceIndexOfPhonemeCount phonemeCount
  let style : Tensor { shape := #[1, 1, KittenTTSConfig.fullStyleDim bundle.cfg], dtype := .Float32, device := bundle.device } :=
    Tensor.slice table 0 idx 1 (_bounds := by simp [idx, voiceIndexOfPhonemeCount]; omega)
  pure (Tensor.reshape style #[1, KittenTTSConfig.fullStyleDim bundle.cfg])

def synthesizePhonemes (bundle : PretrainedBundle) (phonemes : String) (voice : String) (speed : Float := 1.0)
    : IO (KittenTTSOutput (device := bundle.device)) := do
  let ids := bundle.inputIdsFromPhonemes phonemes
  let seq := ids.size
  let inputIds := ((← IO.ofExcept (Indices.ofArray? (ids.map (·.toNat)) bundle.cfg.nToken)).reshape #[1, seq] (by simp [seq])).to bundle.device
  let refStyle ← bundle.loadVoiceStyle voice phonemes.length
  bundle.model.synthesizeIds inputIds refStyle speed

def synthesizePhonemesToFile
    (bundle : PretrainedBundle)
    (phonemes : String)
    (voice : String)
    (outPath : String)
    (speed : Float := 1.0)
    : IO (KittenTTSOutput (device := bundle.device)) := do
  let out ← bundle.synthesizePhonemes phonemes voice speed
  let outPath ← expandHome outPath
  if let some parent := (System.FilePath.mk outPath).parent then
    if !parent.toString.isEmpty then IO.FS.createDirAll parent
  if outPath.endsWith ".safetensors" then
    Tensor.saveSafeTensor out.audio.2 outPath "audio"
  else
    Tensor.saveWav out.audio.2 outPath bundle.cfg.sampleRate
  pure out

end PretrainedBundle

namespace Model

/-- Load the checkpoint in `modelDir`: `config.json`, `model.safetensors` and
the vocabulary. -/
def loadFromPretrained
    (device : Device)
    (modelDir : String)
    (defaults : KittenTTSConfig := {})
    (log : Handlers := {})
    : IO PretrainedBundle := do
  let cfg0 ← KittenTTSConfig.loadFromPretrainedDir modelDir defaults
  let loaded ← Model.loadAutoConfig s!"{modelDir}/model.safetensors" device cfg0 log
  let cfg := loaded.cfg
  let vocab ← loadVocabFromPretrainedDir modelDir cfg.nToken
  let model := loaded.model
  pure { cfg, device := loaded.device, model, vocab, modelDir }

end Model

end Tyr.KittenTTS
