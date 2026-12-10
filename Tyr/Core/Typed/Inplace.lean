import Tyr.Core.Typed.Tensor
import Tyr.Core.FFI.OwnedKV

/- Tyr/Core/Typed/Inplace.lean

  Inference-only allocation of tensors that must not share storage, and the
  count of value updates that copied their destination instead of writing in
  place. -/

namespace Tyr.Data

open Tyr.Data.Native

/-- Allocate an independent inference tensor copy, retaining the full static
spec. The IO effect prevents Lean from merging identical allocations when
distinct mutable buffers are required. -/
def cloneInferenceIO {σ : StaticSpec} (src : @& Tensor σ) : IO (Tensor σ) := do
  pure (Tensor.ofRaw! (← cloneInferenceIORaw src.raw))

/-- How many value updates (`sliceScatter` and the other writes
that reuse an unshared destination) copied their destination instead of writing
in place, and how many bytes those copies took, since the process started. -/
structure ValueUpdateCopies where
  count : Nat
  bytes : Nat
  deriving Repr, BEq

def valueUpdateCopies : IO ValueUpdateCopies := do
  pure { count := (← valueUpdateCopiesRaw).toNat, bytes := (← valueUpdateCopyBytesRaw).toNat }

end Tyr.Data
