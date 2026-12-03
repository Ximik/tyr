import Tyr.Core.Typed.Tensor
import Tyr.Core.FFI.OwnedKV

/- Tyr/Core/Typed/Inplace.lean

  Effectful inference-only tensor updates for KV-cache storage.
  Each update returns the destination value to use next; retained aliases
  preserve their values. Native updates consume the destination ownership
  token and reuse storage only when it is safe. -/

namespace Tyr.Data

open Tyr.Data.Native

/-- Return the destination with the requested slice replaced. Retained aliases
keep their original values. The native operation disables autograd for the copy. -/
def copySliceIO {σ σsrc : StaticSpec} (dst : Tensor σ) (dim start : Nat)
    (src : @& Tensor σsrc)
    (_h : Shape.SliceScatterCompatible σ.shape σsrc.shape dim := by
      first | exact of_decide_eq_true rfl | (simp <;> fail "incompatible slice copy shapes"))
    (_bound : start + σsrc.shape.getD dim 0 ≤ σ.shape.getD dim 0 := by
      first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) : IO (Tensor σ) := do
  let raw ← copySliceIORaw dst.raw dim start src.raw
  pure (Tensor.ofRaw! raw)

/-- Allocate an independent inference tensor copy, retaining the full static
spec. The IO effect prevents Lean from merging identical allocations when
distinct mutable buffers are required. -/
def cloneInferenceIO {σ : StaticSpec} (src : @& Tensor σ) : IO (Tensor σ) := do
  pure (Tensor.ofRaw! (← cloneInferenceIORaw src.raw))

/-- How many value updates (`sliceScatter`, `copySliceIO` and the other writes
that reuse an unshared destination) copied their destination instead of writing
in place, and how many bytes those copies took, since the process started. -/
structure ValueUpdateCopies where
  count : Nat
  bytes : Nat
  deriving Repr, BEq

def valueUpdateCopies : IO ValueUpdateCopies := do
  pure { count := (← valueUpdateCopiesRaw).toNat, bytes := (← valueUpdateCopyBytesRaw).toNat }

end Tyr.Data
