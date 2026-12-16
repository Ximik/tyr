import Tyr.Core.FFI.Basic.PosNat

namespace Tyr.Audio.Input

/-- Start capturing from the default input device into a buffer of about 30 s;
    under backpressure the oldest samples are dropped. Restarting discards what
    was buffered. -/
@[extern "lean_tyr_audio_input_start"]
opaque start (sampleRate : PosNat := 16000) (channels : PosNat := 1) (bufferMs : Nat := 100) : IO Unit

/-- Up to `maxSamples` interleaved samples; waits up to `blockMs` for the first
    one and returns an empty array on timeout. -/
@[extern "lean_tyr_audio_input_read"]
opaque read (maxSamples : @& Nat) (blockMs : Nat := 250) : IO (Array Float)

/-- `read` into an unboxed `FloatArray`. -/
@[extern "lean_tyr_audio_input_read_buffer"]
opaque readBuffer (maxSamples : @& Nat) (blockMs : Nat := 250) : IO FloatArray

@[extern "lean_tyr_audio_input_stop"]
opaque stop : IO Unit

end Tyr.Audio.Input
