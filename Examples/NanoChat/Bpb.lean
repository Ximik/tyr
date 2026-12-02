/-
  Examples/NanoChat/Bpb.lean

  `evaluate_bpb` (`nanochat/loss_eval.py`): the bits per byte of the model's
  targets over `steps` batches, summed over all ranks; an error when they
  count no byte.
-/
import Examples.NanoChat.GPT
import Tyr.Lib.Tokenizer.TokenBytes
import Tyr.Lib.Distributed

namespace Examples.NanoChat.Bpb

open Tyr Tyr.Tokenizer Examples.NanoChat.GPT

variable {device : Device}

/-- One batch: inputs, targets, and which targets count (`none`: all). -/
structure Batch (batch seq vocab : Nat) (device : Device) where
  inputs : Indices #[batch, seq] vocab device
  targets : Indices #[batch, seq] vocab device
  valid : Option (Tensor ⟨#[batch, seq], .Bool, device⟩) := none

def evaluate {cfg : Config} {dtype : DType} [Compute dtype] {batch seq : Nat}
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (hseq : seq ≤ cfg.rotaryLen) (tokenBytes : TokenBytes cfg.vocabSize device)
    (next : IO (Batch batch seq cfg.vocabSize device)) (steps : Nat) : IO Float := do
  let mut sums := BpbSums.zero device
  for _ in [:steps] do
    let b ← next
    let loss := lossPerToken (← m.forward rope b.inputs hseq) b.targets
    sums := sums.add tokenBytes (Tensor.detach loss) (b.targets.reshape #[batch * seq])
      (b.valid.map (·.reshape #[batch * seq]))
  if ← Distributed.isInitialized then
    sums := { nats := ← Distributed.allReduce sums.nats .sum, bytes := ← Distributed.allReduce sums.bytes .sum }
  match sums.bpb? with
  | some bpb => pure bpb
  | none => throw <| IO.userError s!"bits per byte: {steps} batches counted no byte"

end Examples.NanoChat.Bpb
