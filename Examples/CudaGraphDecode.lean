/-
  Examples/CudaGraphDecode.lean

  Experiment: the time of a Qwen3 decode step run op by op against the same
  step recorded once as a CUDA graph and replayed. The replays all write the
  same cache position, so their tokens are meaningless; their kernels are those
  of a real step.

  `CudaGraphDecode <weights dir> [steps] [prompt length]`
-/
import Tyr.Model.Qwen3
import Tyr.Core.FFI.CudaGraph
import Examples.Parity.LM

namespace Examples.CudaGraphDecode

open Tyr Tyr.Qwen3

variable {device : Device} {cfg : Config}

abbrev Caches (cfg : Config) (cap len : Nat) :=
  Qwen.LayerKVCaches (device := device) cfg .Float32 1 cap len

abbrev Embed (cfg : Config) (device : Device) :=
  Tensor { device := device, shape := #[1, 1, cfg.hidden_size], dtype := .Float32 }

/-- One greedy decode step: the embedding of the next token, and the caches
one position longer. -/
def step {cap len : Nat}
    (m : Qwen3ForCausalLM (device := device) cfg)
    (cosAll sinAll : Tensor { device := device, shape := #[cap, cfg.half_head_dim], dtype := .Float32 })
    (emb : Embed cfg device) (caches : Caches (device := device) cfg cap len) (h : len < cap) :
    Embed cfg device × Caches (device := device) cfg cap (len + 1) :=
  let (hidden, caches) := m.model.forwardCached cosAll sinAll emb caches (by omega)
  let logits : Tensor { device := device, shape := #[1, cfg.vocab_size], dtype := .Float32 } :=
    (Tensor.linear3d hidden m.lmHead).reshape #[1, cfg.vocab_size]
  let next : Indices #[1, 1] cfg.vocab_size device :=
    (Tensor.argmax logits 1 (_nonempty := by simpa using cfg.vocab_size.property)).reshape #[1, 1]
  (m.embedTokens next, caches)

/-- The state after `n` steps from position `len`. -/
structure State (cfg : Config) (device : Device) (cap : Nat) where
  len : Nat
  emb : Embed cfg device
  caches : Caches (device := device) cfg cap len

def steps {cap : Nat}
    (m : Qwen3ForCausalLM (device := device) cfg)
    (cosAll sinAll : Tensor { device := device, shape := #[cap, cfg.half_head_dim], dtype := .Float32 }) :
    (n : Nat) → {len : Nat} → Embed cfg device → Caches (device := device) cfg cap len → len + n ≤ cap →
      State cfg device cap
  | 0, len, emb, caches, _ => ⟨len, emb, caches⟩
  | n + 1, _, emb, caches, h =>
    let (emb, caches) := step m cosAll sinAll emb caches (by omega)
    steps m cosAll sinAll n emb caches (by omega)

/-- `emb` itself, as an action: pure code reading the result runs after it. -/
def pin (emb : Embed cfg device) : IO (Embed cfg device) :=
  return Tensor.ofRaw! (← CudaGraph.pass emb.raw)

def seconds (start : Nat) : IO Float := do
  cuda_synchronize
  return ((← IO.monoNanosNow) - start).toFloat / 1e9

def run (weights : System.FilePath) (n promptLen : Nat) : IO Unit := do
  let device ← Device.acquire (.CUDA 0)
  let cfg ← Config.loadFromPretrainedDir weights.toString
  let m ← Qwen3ForCausalLM.load weights cfg device
  let support ← DType.Float32.acquireConstantSupport device
  let _ := support.down
  let cap := promptLen + 2 * n + 1
  let ⟨hPrompt⟩ ← if h : 0 < promptLen then pure (PLift.up h) else
    throw <| IO.userError "the prompt length must be positive"
  let prompt ← Examples.Parity.LM.tokenMatrix #[(Array.range promptLen).map (· + 1)] 1 promptLen
    cfg.vocab_size device
  let (cosAll, sinAll) := Tensor.rotaryFreqs cap cfg.half_head_dim cfg.rope_theta device
  let caches0 ← Qwen.allocKVCachesIO cfg .Float32 1 cap device (by omega)
  let (_, caches) := m.model.forwardCached cosAll sinAll (m.embedTokens prompt) caches0 (by omega)
  let caches : Caches (device := device) cfg cap promptLen := Nat.zero_add promptLen ▸ caches
  let emb0 : Embed cfg device := m.embedTokens (← Examples.Parity.LM.tokenMatrix #[#[1]] 1 1 cfg.vocab_size device)

  -- Warm-up: the first `n` steps.
  let warm := steps m cosAll sinAll n emb0 caches (by omega)
  CudaGraph.use warm.emb.raw
  cuda_synchronize

  -- Op by op: the next `n` steps.
  let ⟨len, emb, caches⟩ := warm
  let ⟨hLen⟩ ← if h : len + n + 1 ≤ cap then pure (PLift.up h) else
    throw <| IO.userError "the warm-up left fewer positions than expected"
  cuda_synchronize
  let start ← IO.monoNanosNow
  let emb ← pin emb
  let eager := steps m cosAll sinAll n emb caches (by omega)
  CudaGraph.use eager.emb.raw
  let eagerSeconds ← seconds start
  IO.println s!"op by op: {n} steps in {eagerSeconds} s, {eagerSeconds * 1000 / n.toFloat} ms per step"

  -- Recorded once at the next position, then replayed `n` times.
  let ⟨len, emb, caches⟩ := eager
  let ⟨hNext⟩ ← if h : len < cap then pure (PLift.up h) else
    throw <| IO.userError "no position left for the recorded step"
  let copiesBefore ← Data.valueUpdateCopies
  CudaGraph.captureBegin
  let emb ← pin emb
  let (next, _) := step m cosAll sinAll emb caches hNext
  CudaGraph.use next.raw
  CudaGraph.captureEnd
  let copies := (← Data.valueUpdateCopies).count - copiesBefore.count
  IO.println s!"recorded one step; value updates that copied while recording: {copies}"
  for _ in [0:3] do CudaGraph.replay
  cuda_synchronize
  let start ← IO.monoNanosNow
  for _ in [0:n] do CudaGraph.replay
  let graphSeconds ← seconds start
  IO.println s!"graph: {n} replays in {graphSeconds} s, {graphSeconds * 1000 / n.toFloat} ms per step"
  IO.println s!"speed-up: {eagerSeconds / graphSeconds}x"

end Examples.CudaGraphDecode

def main (argv : List String) : IO UInt32 := do
  match argv with
  | weights :: rest =>
    let n := (rest[0]?.bind String.toNat?).getD 64
    let promptLen := (rest[1]?.bind String.toNat?).getD 32
    Examples.CudaGraphDecode.run weights n promptLen
    return 0
  | [] =>
    IO.eprintln "usage: CudaGraphDecode <weights dir> [steps] [prompt length]"
    return 2
