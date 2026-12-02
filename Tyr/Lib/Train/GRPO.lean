/-
  Tyr/Lib/Train/GRPO.lean

  On-policy policy gradient over groups of sampled completions: each
  completion's advantage is its reward minus the mean reward of its group,
  applied to every token it was sampled for; and pass@k of graded samples.
-/
import Tyr.Core.Typed
import Tyr.Core.Typed.Neural

namespace Tyr.Train.GRPO

open Tyr

variable {device : Device}

/-- Each reward minus the mean of `rewards`. -/
def advantages {n : Nat} (rewards : Tensor ⟨#[n], .Float32, device⟩) : Tensor ⟨#[n], .Float32, device⟩ :=
  rewards - (Tensor.meanAll rewards).broadcastTo #[n]

/-- The negated policy-gradient objective of one pass over `batch`
completions: the sum over trained tokens of log-probability times the
completion's advantage, divided by the number of trained tokens (at least
one), `passes` and `examples`, the passes and examples whose gradients
accumulate into one step. -/
def loss {batch seq : Nat} (logProbs : Tensor ⟨#[batch, seq], .Float32, device⟩)
    (advantages : Tensor ⟨#[batch], .Float32, device⟩) (trained : Tensor ⟨#[batch, seq], .Bool, device⟩)
    (passes examples : PosNat) : Tensor ⟨#[], .Float32, device⟩ :=
  let mask := Tensor.toFloat32 trained
  let objective := Tensor.sumAll (logProbs * mask * (advantages.reshape #[batch, 1]).broadcastTo #[batch, seq])
  let count := Tensor.clampMin (Tensor.sumAll mask) 1.0
  Tensor.mulScalar (objective / Tensor.mulScalar count (passes.val * examples.val).toFloat) (-1.0)

/-- For `k` from 1 to `n`, how many problems have a correct sample among their first `k`. -/
def passCounts (outcomes : Array (Array Bool)) (n : Nat) : Array Nat :=
  (Array.range n).map fun k => (outcomes.filter fun o => (o.extract 0 (k + 1)).any id).size

end Tyr.Train.GRPO
