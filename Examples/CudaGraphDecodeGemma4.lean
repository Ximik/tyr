/-
  Examples/CudaGraphDecodeGemma4.lean

  Experiment: the time of a Gemma 4 greedy decode step run op by op against the
  same step recorded once as a CUDA graph and replayed. The replays all write the
  same cache position, so their tokens are meaningless; their kernels are those
  of a real step. Whether a step records at all is part of the answer: a step
  that reads a device value on the host does not.

  `CudaGraphDecodeGemma4 <weights dir> [steps] [prompt length]`
-/
import Tyr.Model.Gemma4.ConfigIO
import Tyr.Model.Gemma4.Weights
import Tyr.Core.FFI.CudaGraph
import Examples.Parity.LM

namespace Examples.CudaGraphDecodeGemma4

open Tyr Tyr.Gemma4

def seconds (start : Nat) : IO Float := do
  cudaSynchronize
  return ((← IO.monoNanosNow) - start).toFloat / 1e9

def run (weights : System.FilePath) (n promptLen : Nat) : IO Unit := do
  let device ← Device.acquire (.CUDA 0)
  let cfg ← Config.loadFromPretrainedDir weights.toString
  let ⟨dtype, m⟩ ← Gemma4ForCausalLM.load weights cfg device (some ⟨.BFloat16, by decide⟩)
  have : DType.RealFloating dtype.val := inferInstance
  let ⟨hPrompt⟩ ← if h : 0 < promptLen then pure (PLift.up h) else
    throw <| IO.userError "the prompt length must be positive"
  let maxLen := promptLen + 2 * n + 1
  let (sc, ss, fc, fs) := Gemma4ForCausalLM.precomputeDecodeRotary (maxLen := maxLen) cfg device
  let caches ← Gemma4Model.allocCacheIO (dtype := dtype.val) cfg 1 maxLen device (by omega)
  let prompt ← Examples.Parity.LM.tokenMatrix #[(Array.range promptLen).map (· + 1)] 1 promptLen
    cfg.vocab_size device
  let embeds := m.model.embedTokens cfg prompt
  let (logits, caches) := Gemma4ForCausalLM.prefill cfg m embeds
    (m.model.computePerLayerInputs cfg prompt embeds) none caches (by omega) hPrompt sc ss fc fs none
  let next (logits : Tensor { device := device, shape := #[1, cfg.vocab_size], dtype := dtype.val }) :
      Indices #[1, 1] cfg.vocab_size device :=
    (Tensor.argmax logits 1 (_nonempty := by simpa using cfg.vocab_size.property)).reshape #[1, 1]
  let step {len : Nat} (logits : Tensor { device := device, shape := #[1, cfg.vocab_size], dtype := dtype.val })
      (caches : Gemma4Cache (dtype := dtype.val) (device := device) cfg 1 maxLen len) (h : len < maxLen) :=
    Gemma4ForCausalLM.decodeStep cfg m (next logits) caches h sc ss fc fs none
  let pin (logits : Tensor { device := device, shape := #[1, cfg.vocab_size], dtype := dtype.val }) :
      IO (Tensor { device := device, shape := #[1, cfg.vocab_size], dtype := dtype.val }) :=
    return Tensor.ofRaw! (← CudaGraph.pass logits.raw)

  -- Warm-up on the stream capture uses: `n` steps.
  CudaGraph.sideStreamBegin
  let mut logits ← pin logits
  let mut state : (len : Nat) × Gemma4Cache (dtype := dtype.val) (device := device) cfg 1 maxLen len :=
    ⟨promptLen, caches⟩
  for _ in [0:n] do
    let ⟨len, caches⟩ := state
    let ⟨h⟩ ← if h : len < maxLen then pure (PLift.up h) else throw <| IO.userError "cache full"
    let (l, c) := step logits caches h
    logits ← pin l
    state := ⟨len + 1, c⟩
  CudaGraph.sideStreamEnd

  -- Op by op: the next `n` steps.
  cudaSynchronize
  let start ← IO.monoNanosNow
  for _ in [0:n] do
    let ⟨len, caches⟩ := state
    let ⟨h⟩ ← if h : len < maxLen then pure (PLift.up h) else throw <| IO.userError "cache full"
    let (l, c) := step logits caches h
    logits ← pin l
    state := ⟨len + 1, c⟩
  CudaGraph.use logits.raw
  let eagerSeconds ← seconds start
  IO.println s!"op by op: {n} steps in {eagerSeconds} s, {eagerSeconds * 1000 / n.toFloat} ms per step"
  (← IO.getStdout).flush

  -- Recorded once at the next position, then replayed `n` times.
  let ⟨len, caches⟩ := state
  let ⟨h⟩ ← if h : len < maxLen then pure (PLift.up h) else throw <| IO.userError "cache full"
  CudaGraph.captureBegin
  let l ← pin logits
  let (out, _) := step l caches h
  CudaGraph.use out.raw
  CudaGraph.captureEnd
  IO.println "recorded one decode step"
  (← IO.getStdout).flush
  for _ in [0:3] do CudaGraph.replay
  cudaSynchronize
  let start ← IO.monoNanosNow
  for _ in [0:n] do CudaGraph.replay
  let graphSeconds ← seconds start
  IO.println s!"graph: {n} replays in {graphSeconds} s, {graphSeconds * 1000 / n.toFloat} ms per step"
  IO.println s!"speed-up: {eagerSeconds / graphSeconds}x"

end Examples.CudaGraphDecodeGemma4

def main (argv : List String) : IO UInt32 := do
  match argv with
  | weights :: rest =>
    let n := (rest[0]?.bind String.toNat?).getD 64
    let promptLen := (rest[1]?.bind String.toNat?).getD 32
    Examples.CudaGraphDecodeGemma4.run weights n promptLen
    return 0
  | [] =>
    IO.eprintln "usage: CudaGraphDecodeGemma4 <weights dir> [steps] [prompt length]"
    return 2
