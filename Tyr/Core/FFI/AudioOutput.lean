namespace Tyr.Audio.Output

/-- Play a sine tone at `freqHz` for `durationMs` milliseconds on the default
    output device. Blocks until it has played. -/
@[extern "lean_tyr_audio_output_beep"]
opaque beep (freqHz : Float) (durationMs : Nat := 120) (sampleRate : Nat := 44100) : IO Unit

/-- `beep` on a detached thread; returns immediately. A playback failure is not
    reported. Tones play one at a time: a `beep` issued meanwhile waits for it. -/
@[extern "lean_tyr_audio_output_beep_async"]
opaque beepAsync (freqHz : Float) (durationMs : Nat := 120) (sampleRate : Nat := 44100) : IO Unit

/-- Short high-pitched beep (880 Hz, 120ms) — signals recording start. -/
def beepStart : IO Unit := beep 880.0 120

/-- Double beep (660 Hz) — signals transcription complete. -/
def beepDone : IO Unit := do
  beep 660.0 80
  beep 660.0 80

/-- Low beep (440 Hz, 100ms) — signals no speech detected. -/
def beepNoSpeech : IO Unit := beep 440.0 100

end Tyr.Audio.Output
