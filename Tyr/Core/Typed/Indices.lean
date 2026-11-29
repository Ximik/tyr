/-
  Tyr/Core/Typed/Indices.lean

  Tensors of indices below a bound, and the operations that produce and consume
  them.
-/
import Tyr.Core.Typed.Neural

namespace Tyr

/-- Values in `Fin n`, laid out with shape `s` on `dev`. Built only by the
functions of this module, each of which guarantees the bound. -/
structure Indices (s : Shape) (n : Nat) (dev : Device) where
  private mk ::
  private storage : Tensor ⟨s, .Int64, dev⟩

namespace Indices

/-- The largest index the storage holds. -/
private def storageMax : Nat := 9223372036854775807

/-- `0, 1, …, n - 1`. -/
def arange (n : Nat) : Indices #[n] n .CPU :=
  ⟨Tensor.arange n⟩

/-- Uniform samples in `Fin n`; fails when `n` is 0 or exceeds the storage range. -/
def randint (n : Nat) (shape : Shape) (device : Device := .CPU) : IO (Indices shape n device) := do
  if n = 0 ∨ n > storageMax then
    throw <| IO.userError s!"randint needs 0 < n ≤ {storageMax}, got {n}"
  pure ⟨← Tensor.randint 0 n.toInt64 shape device⟩

/-- Integral values checked to lie in `[0, n)`. -/
def ofTensor? {s : Shape} {dev : Device} (t : Tensor ⟨s, .Int64, dev⟩) (n : Nat) :
    Except String (Indices s n dev) :=
  if n = 0 then
    if Shape.numel s = 0 then .ok ⟨t⟩ else .error "no index lies below 0"
  else if RawTensor.allInRange t.raw (min (n - 1) storageMax) then .ok ⟨t⟩
  else .error s!"an index lies outside [0, {n})"

/-- The values as an integral tensor, forgetting the bound. -/
def toTensor {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) : Tensor ⟨s, .Int64, dev⟩ :=
  ix.storage

def reshape {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) (shape' : Shape)
    (h : Shape.numel s = Shape.numel shape' := by
      first
      | exact of_decide_eq_true rfl
      | (simp +zetaDelta [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] <;> omega)) :
    Indices shape' n dev :=
  ⟨Tensor.reshape ix.storage shape' h⟩

def to {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) (device : Device) : Indices s n device :=
  ⟨ix.storage.to device⟩

def broadcastTo {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) (target : Shape)
    (h : Shape.BroadcastToCompatible s target := by broadcast_shape) : Indices target n dev :=
  ⟨Tensor.broadcastTo ix.storage target h⟩

/-- The entries of `data` at `indices`. -/
def indexSelect {m n k : Nat} {dev : Device} (data : Indices #[m] n dev) (indices : Indices #[k] m dev) :
    Indices #[k] n dev :=
  ⟨Tensor.ofRaw! (RawTensor.indexSelect! data.storage.raw 0 indices.storage.raw)⟩

/-- The entries where `mask` is true, in order. -/
def maskedSelect {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev)
    (mask : Tensor ⟨s, .Bool, dev⟩) : Sigma (fun k => Indices #[k] n dev) :=
  let ⟨k, values⟩ := Tensor.maskedSelect ix.storage mask
  ⟨k, ⟨values⟩⟩

/-- Where the entries equal `i`. -/
def eq {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) (i : Fin n) : Tensor ⟨s, .Bool, dev⟩ :=
  Tensor.eqScalar ix.storage i.val.toInt64

def toFinArray {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) : IO (Array (Fin n)) :=
  Tensor.toFinArray n ix.storage

end Indices

namespace Tensor

/-- Positions of the maximum along a valid nonempty axis of an ordered tensor. -/
def argmax {s : Shape} {d : DType} {dev : Device} [DType.Ordered d]
    (t : Tensor ⟨s, d, dev⟩) (dim : Nat)
    (axis : dim < s.size := by first | exact of_decide_eq_true rfl | omega | (simp <;> fail "axis out of range"))
    (_nonempty : 0 < s[dim]'axis := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Indices (Shape.reduce s dim false) s[dim] dev :=
  ⟨Tensor.ofRaw! (RawTensor.argmax! t.raw dim)⟩

/-- The largest `k` entries of ordered rows with sufficient width, and their columns. -/
def topKLast2d {rows cols : Nat} {d : DType} {dev : Device} [DType.Ordered d]
    (input : Tensor ⟨#[rows, cols], d, dev⟩) (k : Nat)
    (_range : k ≤ cols := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Tensor ⟨#[rows, k], d, dev⟩ × Indices #[rows, k] cols dev :=
  let (values, indices) := RawTensor.topKLast2d! input.raw k 1
  (Tensor.ofRaw! values, ⟨Tensor.ofRaw! indices⟩)

/-- The entries of `data` at `indices`. -/
def indexSelect {n k : Nat} {d : DType} {dev : Device}
    (data : Tensor ⟨#[n], d, dev⟩) (indices : Indices #[k] n dev) : Tensor ⟨#[k], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.indexSelect! data.raw 0 indices.storage.raw)

end Tensor

end Tyr
