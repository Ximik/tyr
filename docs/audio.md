# Audio capture, playback, and inference utilities

Two small support layers sit behind the voice demos:

- `Tyr/Core/FFI/AudioInput.lean`, `Tyr/Core/FFI/AudioOutput.lean` — microphone
  capture and speaker feedback on the default device, on macOS and Linux (miniaudio).
- `Tyr/Inference/` — a shape-indexed KV cache for autoregressive decode loops.

Use them when building voice-driven or streaming applications on top of Tyr's
audio models. The models themselves (Whisper, Qwen3ASR, KittenTTS, Qwen3TTS,
SileroVAD) are covered in [Audio and speech models](models/audio-speech.md);
this chapter is about getting samples in and out of the process and about the
decode-time cache. Neither module is re-exported by the root `Tyr.lean`
aggregator — import the submodules directly.

## Architecture and main abstractions

### Audio: thin façades over C++ globals

Both audio modules are `@[extern]` bindings to `cc/src/tyr_audio.cpp`; every
piece of state (the capture device, a sample FIFO, lifecycle mutexes) lives in C++.

miniaudio is compiled into `libTyrC`. On Linux it loads ALSA, PulseAudio or
JACK at run time, so building needs none of them; on macOS it links CoreAudio.

Capture is a **global singleton**: `Input.start` opens a capture device whose
callback pushes interleaved Float32 frames onto a `std::deque` FIFO, and
`read`/`readBuffer` drain it. The FIFO is capped at ~30 s of audio
(`cc/src/tyr_audio.cpp`); under sustained backpressure the oldest
audio is silently dropped. `stop` tears down the queue and clears the FIFO.
Only one capture session can be active at a time.

The currency at the model boundary is a 16 kHz mono waveform as `Array Float`
(see [Audio and speech models](models/audio-speech.md)). Inside capture loops,
samples flow through core `FloatArray` (from `readBuffer`) to avoid per-element
boxing of `Array Float`; convert once with `.data` when handing off to a model
frontend.

### Inference: a preallocated, shape-indexed KV cache

`Tyr.KVCache` (`Tyr/Lib/KVCache.lean`) is one layer's key/value cache for
decode loops:
`KVCache batch numKvHeads headDim cap len dtype` holds K and V buffers of shape
`[batch, numKvHeads, cap, headDim]` whose first `len` positions are filled. The
position is in the type: `append` of `t` positions needs `len + t ≤ cap` and
returns the cache at `len + t`, and `lastKV n` needs `n ≤ len`.

## Key APIs

### `Tyr.Audio.Input` (`Tyr/Core/FFI/AudioInput.lean`)

```lean
opaque start (sampleRate : UInt64 := 16000) (channels : UInt64 := 1)
    (bufferMs : UInt64 := 100) : IO Unit
opaque read (maxSamples : UInt64) (blockMs : UInt64 := 250) : IO (Array Float)
opaque readBuffer (maxSamples : UInt64) (blockMs : UInt64 := 250) : IO FloatArray
opaque stop : IO Unit
opaque rms (xs : @& Array Float) : IO Float
```

- `start` validates parameters and fails with `IO.userError` if there is no
  capture device or it cannot start — e.g. missing microphone permission.
- `read`/`readBuffer` poll the FIFO in 5 ms naps until at least one sample is
  available, capture stops, or the `blockMs` deadline passes; they then drain
  up to `maxSamples`. The result can be shorter than requested, or empty on
  timeout — always handle the empty case.
- `readBuffer` is the unboxed variant; prefer it in tight capture loops.
  `read` boxes every sample and is fine for hop-wise streaming.
- `rms` is a native-loop RMS over a boxed array (works on all platforms).

### `Tyr.Audio.Output` (`Tyr/Core/FFI/AudioOutput.lean`)

```lean
opaque beep (freqHz : @& PosNat) (durationMs : PosNat := 120)
    (sampleRate : PosNat := 44100) : IO Unit
opaque beepAsync (freqHz : @& PosNat) (durationMs : PosNat := 120)
    (sampleRate : PosNat := 44100) : IO Unit

def beepStart : IO Unit    -- 880 Hz, 120 ms — recording started
def beepDone : IO Unit     -- two 660 Hz, 80 ms beeps — transcription done
def beepNoSpeech : IO Unit -- 440 Hz, 100 ms — no speech detected
```

Blocking sine tones at 0.3 volume with a 5 ms fade envelope to avoid clicks;
`beep` fails with `IO.userError` when there is no playback device.
`beepAsync` plays on a detached thread and does not report failures. Tones play
one at a time: a `beep` issued while an async tone plays waits for it.

### `Tyr.Attention.GroupedQueryAttention.KVCache` (`Tyr/Lib/Attention.lean`)

| Operation | Behavior |
| --- | --- |
| `KVCache.allocIO` | Allocates independent K and V buffers of capacity `cap` on a device, in `IO` |
| `KVCache.append` | Writes `t` positions of K and V at `len` and returns the cache at `len + t` |
| `KVCache.lastKV` | The K and V of the last `n` filled positions |
| `KVCache.expandBatchIO` | A cache of `n` rows, each a copy of a one-row cache |

Appends use the tensors `Tensor.sliceScatter` returns; an earlier cache or `lastKV` view
keeps its values. Thread the returned cache into the next decode step.

### Recording with voice-activity detection

Reconstructed example (from `Examples/Whisper/VoiceMode.lean`, beeps
and `start`/`stop` at lines 255-256 and 368-393). The real demo records until
trailing silence, keeping a 500 ms pre-roll so speech onset is not clipped;
audio flows through unboxed `FloatArray`s and is boxed once at the model
boundary. `appendSamples`, `keepLast` and `rms` are small `FloatArray` folds
defined in that file:

```lean
import Tyr.Core.FFI.AudioInput
import Tyr.Core.FFI.AudioOutput

/-- Record 16 kHz mono audio until 1.5 s of trailing silence. -/
def recordUntilSilence : IO (Array Float) := do
  let sampleRate : UInt64 := 16000
  let speechRmsThreshold := 0.008                 -- VoiceMode default
  let preRollSamples := sampleRate.toNat / 2      -- 500 ms
  Tyr.Audio.Output.beepStart                 -- cue the user
  Tyr.Audio.Input.start sampleRate 1 100
  let mut buf := FloatArray.emptyWithCapacity (sampleRate.toNat * 10)
  let mut recording := false
  let mut silenceSamples : Nat := 0
  while buf.size < sampleRate.toNat * 30 do       -- 30 s hard cap
    let pcm ← Tyr.Audio.Input.readBuffer (sampleRate / 10) 250  -- 100 ms chunks
    if pcm.size == 0 then continue                -- read timed out
    let level := rms pcm
    buf := appendSamples buf pcm
    if level >= speechRmsThreshold then
      recording := true
      silenceSamples := 0
    else if !recording then
      buf := keepLast buf preRollSamples          -- slide the pre-roll window
    else
      silenceSamples := silenceSamples + pcm.size
      if silenceSamples >= sampleRate.toNat * 3 / 2 then break  -- 1.5 s silence
  Tyr.Audio.Input.stop
  if !recording then Tyr.Audio.Output.beepNoSpeech
  pure buf.data                                   -- box once, hand to the model
```

For hop-wise streaming recognition, read fixed-size hops with the boxed
`Input.read` and push each hop into the model session, stopping capture in
both the success and `catch` branches — see
`Examples/Qwen3ASR/LiveMicTrueStream.lean`.

### Cached decode step

One decode step of a layer with GQA, attending to every filled position:

```lean
import Tyr.Lib.KVCache
open Tyr

def decodeStep {batch cap len kvHeads : Nat}
    (cache : KVCache (device := .CPU) batch kvHeads 128 cap len .BFloat16) (h : len < cap)
    (q : Tensor { shape := #[batch, 32, 1, 128], dtype := .BFloat16, device := .CPU })
    (k v : Tensor { shape := #[batch, kvHeads, 1, 128], dtype := .BFloat16, device := .CPU })
    (hkv : kvHeads ∣ 32) :
    KVCache (device := .CPU) batch kvHeads 128 cap (len + 1) .BFloat16 ×
      Tensor { shape := #[batch, 32, 1, 128], dtype := .BFloat16, device := .CPU } :=
  let cache := cache.append k v h
  let (keys, values) := cache.lastKV (len + 1) (Nat.le_refl _)
  (cache, Tensor.attentionGQAQKV q keys values false hkv)
```

## Related guides

- [Audio and speech models](models/audio-speech.md) — the models these
  utilities feed: Whisper, Qwen3ASR, SileroVAD, KittenTTS, Qwen3TTS.
- [Tensors](core/tensors.md) — `Tensor σ`, indexed slices and explicit cache copies, and
  the device model used by the cache.
- [TensorStruct](core/tensorstruct.md) — the generic traversal class behind the
  cache instances.
- [Getting started](getting-started.md) — building and running the examples
  referenced above.

This chapter is a guide, not a symbol dump. Exhaustive, per-definition
documentation for the audio bindings and `Tyr.Inference` is generated by doc-gen4; see
`docbuild/` for the API reference build.
