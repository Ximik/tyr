/-
  Tyr/Lib/Audio/Waveform.lean

  Mono waveform resampling, range normalization and loading at 16 kHz.
-/
import Tyr.Core.FFI.Runtime
import Tyr.IO.Audio
import Tyr.IO.Path
open Tyr.Path

namespace Tyr.Audio

private def clamp01 (x : Float) : Float :=
  if x > 1.0 then 1.0 else if x < (-1.0) then -1.0 else x

/-- `audio` divided by its peak when the peak exceeds 1, clamped to `[-1, 1]`. -/
def normalizeFloatRange (audio : Array Float) : Array Float :=
  if audio.isEmpty then
    audio
  else
    Id.run do
      let mut peak : Float := 0.0
      for x in audio do
        let a := Float.abs x
        if a > peak then
          peak := a
      let scale : Float := if peak > 1.0 then peak else 1.0
      let mut out : Array Float := Array.mkEmpty audio.size
      for x in audio do
        out := out.push (clamp01 (x / scale))
      out

/-- Linear-interpolation resampling from `srcRate` to `targetRate`. -/
def resampleLinear (audio : Array Float) (srcRate targetRate : Nat) : Array Float :=
  if hTrivial : audio.size = 0 ∨ srcRate = targetRate ∨ srcRate = 0 ∨ targetRate = 0 then
    audio
  else
    let inSize := audio.size
    let outSize := (inSize * targetRate) / srcRate
    if outSize == 0 then
      #[]
    else
      Id.run do
        let mut out : Array Float := Array.mkEmpty outSize
        let srcNat := srcRate
        let dstNat := targetRate
        for i in [:outSize] do
          let srcNum := i * srcNat
          let idx0 := srcNum / dstNat
          let rem := srcNum % dstNat
          let i0 : Fin audio.size :=
            if h : idx0 < audio.size then ⟨idx0, h⟩ else ⟨audio.size - 1, by omega⟩
          let i1 : Fin audio.size := if h : i0.val + 1 < audio.size then ⟨i0.val + 1, h⟩ else i0
          let w := rem.toFloat / targetRate.toFloat
          let v0 := audio[i0]
          let v1 := audio[i1]
          out := out.push ((1.0 - w) * v0 + w * v1)
        out

/-- A PCM16 WAV file as a 16 kHz mono waveform normalized by `normalizeFloatRange`;
    a leading `~` in `path` is the home directory. -/
def normalizeAudioTo16kFromWav (path : System.FilePath) : IO (Array Float) := do
  let path ← expandHome path
  let (sr, wav) ← loadMonoPcm16Wav path
  if sr.val == 16000 then
    pure (normalizeFloatRange wav)
  else
    pure (normalizeFloatRange (← Data.resampleSoxrHQ wav sr.val 16000))

end Tyr.Audio
