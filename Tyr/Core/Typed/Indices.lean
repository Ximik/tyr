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
private def storageMax : Nat := Int64.maxValue.toInt.toNat

/-- `0, 1, …, n - 1`. -/
def arange (n : Nat) : Indices #[n] n .CPU :=
  ⟨Tensor.arange n⟩

/-- `f 0, f 1, …, f (k - 1)`. -/
def ofFn {k n : Nat} (f : Fin k → Fin n) : Indices #[k] n .CPU :=
  ⟨Tensor.fromInt64ArrayShaped (Array.ofFn fun i => (f i).val.toInt64) #[k] (by simp)⟩

/-- Uniform samples in `Fin n`. -/
def randint (n : Nat) (shape : Shape) (device : Device := .CPU)
    (_pos : 0 < n := by first | exact Nat.pos_of_ne_zero (NeZero.ne _) | decide | omega) :
    IO (Indices shape n device) := do
  pure ⟨← Tensor.randintBelow ⟨n, _pos⟩ shape device⟩

/-- `i` at every position of `shape`. -/
def full (shape : Shape) {n : Nat} (i : Fin n) (device : Device := .CPU) : Indices shape n device :=
  ⟨(Tensor.fullInt shape i.val.toInt64).to device⟩

/-- Bytes as indices below 256. -/
def ofBytes {s : Shape} {dev : Device} (t : Tensor ⟨s, .UInt8, dev⟩) : Indices s 256 dev :=
  ⟨t.toInt64⟩

/-- Host values checked to lie in `[0, n)`. -/
def ofArray? (values : Array Nat) (n : Nat) : Except String (Indices #[values.size] n .CPU) :=
  if h : ∀ i : Fin values.size, values[i] < n then
    .ok (ofFn fun i => ⟨values[i], h i⟩)
  else .error s!"an index lies outside [0, {n})"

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

def cat {s1 s2 : Shape} {n : Nat} {dev : Device} (a : Indices s1 n dev) (b : Indices s2 n dev)
    (dim : Nat) (h : Shape.CatCompatible s1 s2 dim := by cat_shape) : Indices (Shape.cat s1 s2 dim) n dev :=
  ⟨Tensor.cat a.storage b.storage dim h⟩

def catVector {s : Shape} {n k : Nat} {dev : Device} (parts : Vector (Indices s n dev) k) (dim : Nat)
    (h : Shape.CatVectorCompatible s dim k := by cat_shape) : Indices (Shape.catVector s dim k) n dev :=
  ⟨Tensor.catVector (parts.map (·.storage)) dim h⟩

def slice {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) (dim start len : Nat)
    (_axis : dim < s.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range"))
    (_bounds : start + len ≤ s[dim]'_axis := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Indices (s.setIfInBounds dim len) n dev :=
  ⟨Tensor.slice ix.storage dim start len _axis _bounds⟩

def transpose {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) (dim0 dim1 : Nat)
    (h0 : dim0 < s.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range"))
    (h1 : dim1 < s.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range")) :
    Indices (Shape.transpose s dim0 dim1) n dev :=
  ⟨Tensor.transpose ix.storage dim0 dim1 h0 h1⟩

/-- `a` where `condition` holds, `b` elsewhere. -/
def whereSelect {s : Shape} {n : Nat} {dev : Device} (condition : Tensor ⟨s, .Bool, dev⟩)
    (a b : Indices s n dev) : Indices s n dev :=
  ⟨Tensor.whereSelect condition a.storage b.storage⟩

/-- The same values under a larger bound. -/
def widen {s : Shape} {n m : Nat} {dev : Device} (ix : Indices s n dev)
    (_h : n ≤ m := by first | exact of_decide_eq_true rfl | omega) : Indices s m dev :=
  ⟨ix.storage⟩

/-- The entries of `ix` at `indices` along `dim`. -/
def gather {s t : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) (dim : Nat)
    (indices : Indices t (s.getD dim 0) dev)
    (_h : Shape.GatherCompatible s t dim := by
      first | exact of_decide_eq_true rfl | (simp <;> fail "incompatible gather shapes")) : Indices t n dev :=
  ⟨Tensor.ofRaw! (RawTensor.gather! ix.storage.raw dim indices.storage.raw)⟩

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

private unsafe def toFinArrayUnsafe {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) :
    Array (Fin n) :=
  unsafeCast (RawTensor.toNatArrayBelow! ix.storage.raw n)

/-- The indices as host values. They lie below `n` by construction of `Indices`,
so `Fin n` needs no check in Lean; `Fin n` has the runtime representation of
its `Nat`. -/
@[implemented_by toFinArrayUnsafe]
opaque toFinArray {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev) : Array (Fin n)

/-- The indices as host values, one per element; a shape with elements needs
`n` to be nonzero. The native conversion returns one value per element; another
count aborts with a report. -/
def toFinVector {s : Shape} {n : Nat} {dev : Device} (ix : Indices s n dev)
    (_bound : Shape.numel s ≠ 0 → n ≠ 0 := by first | exact fun _ => NeZero.ne _ | (intro _; omega)) :
    Vector (Fin n) (Shape.numel s) :=
  if hEmpty : Shape.numel s = 0 then (#v[] : Vector (Fin n) 0).cast hEmpty.symm
  else
    have : NeZero n := ⟨_bound hEmpty⟩
    let values := toFinArray ix
    if h : values.size = Shape.numel s then ⟨values, h⟩
    else nativeInvariantFailure s!"{decl_name%}: {values.size} values for {Shape.numel s} elements"

end Indices

namespace Tensor

/-- Positions of the maximum along a valid nonempty axis of an ordered tensor. -/
def argmax {s : Shape} {d : DType} {dev : Device} [DType.Ordered d] [DType.NonBool d]
    (t : Tensor ⟨s, d, dev⟩) (dim : Nat)
    (axis : dim < s.size := by first | exact of_decide_eq_true rfl | omega | (simp <;> fail "axis out of range"))
    (_nonempty : 0 < s[dim]'axis := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Indices (Shape.reduce s dim false) s[dim] dev :=
  ⟨Tensor.ofRaw! (RawTensor.argmax! t.raw dim)⟩

/-- The maximum along a nonempty last axis of an ordered tensor, and its position. -/
def maxLast3d {batch seq vocab : Nat} {d : DType} {dev : Device} [DType.Ordered d] [DType.NonBool d]
    (input : Tensor ⟨#[batch, seq, vocab], d, dev⟩)
    (_nonempty : 0 < vocab := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Tensor ⟨#[batch, seq], d, dev⟩ × Indices #[batch, seq] vocab dev :=
  let (values, indices) := RawTensor.maxLast3d! input.raw 2
  (Tensor.ofRaw! values, ⟨Tensor.ofRaw! indices⟩)

/-- The largest `k` entries of ordered rows with sufficient width, and their columns. -/
def topKLast2d {rows cols : Nat} {d : DType} {dev : Device} [DType.Ordered d] [DType.NonBool d]
    (input : Tensor ⟨#[rows, cols], d, dev⟩) (k : Nat)
    (_range : k ≤ cols := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Tensor ⟨#[rows, k], d, dev⟩ × Indices #[rows, k] cols dev :=
  let (values, indices) := RawTensor.topKLast2d! input.raw k 1
  (Tensor.ofRaw! values, ⟨Tensor.ofRaw! indices⟩)

/-- The rows of `weight` at `indices`. -/
def embedding {batch seq vocab embed : Nat} {d : DType} {dev : Device}
    (indices : Indices #[batch, seq] vocab dev)
    (weight : Tensor ⟨#[vocab, embed], d, dev⟩) : Tensor ⟨#[batch, seq, embed], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.embedding! indices.storage.raw weight.raw)

/-- The rows of `weight` at `indices`. -/
def embedding1d {seq vocab embed : Nat} {d : DType} {dev : Device}
    (indices : Indices #[seq] vocab dev)
    (weight : Tensor ⟨#[vocab, embed], d, dev⟩) : Tensor ⟨#[seq, embed], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.embedding! indices.storage.raw weight.raw)

/-- The entries of `data` at `indices`. -/
def indexSelect {n k : Nat} {d : DType} {dev : Device}
    (data : Tensor ⟨#[n], d, dev⟩) (indices : Indices #[k] n dev) : Tensor ⟨#[k], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.indexSelect! data.raw 0 indices.storage.raw)

/-- The rows of `data` at `indices`. -/
def indexSelectRows {n c k : Nat} {d : DType} {dev : Device}
    (data : Tensor ⟨#[n, c], d, dev⟩) (indices : Indices #[k] n dev) : Tensor ⟨#[k, c], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.indexSelect! data.raw 0 indices.storage.raw)

/-- `numSamples` columns per row of a matrix of nonnegative weights, drawn from
the row in proportion to them; without replacement a row gives at most as many
samples as it has columns. A row with a negative or non-finite weight, or with
fewer positive weights than samples drawn without replacement, is an error. -/
def multinomial {n v : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (probs : Tensor ⟨#[n, v], d, dev⟩) (numSamples : Nat) [NeZero numSamples] (replacement : Bool := false)
    (_fits : replacement = true ∨ numSamples ≤ v := by
      first | exact Or.inl rfl | exact Or.inr (by omega) | exact Or.inr (by assumption)) :
    IO (Indices #[n, numSamples] v dev) := do
  let raw ← RawTensor.multinomial! probs.raw numSamples replacement
  pure ⟨Tensor.ofRaw! raw⟩

/-- The entries of `input` at `indices` along `dim`: the result has the indices' shape. -/
def gather {s indicesShape : Shape} {d : DType} {dev : Device}
    (input : Tensor ⟨s, d, dev⟩) (dim : Nat)
    (indices : Indices indicesShape (s.getD dim 0) dev)
    (_h : Shape.GatherCompatible s indicesShape dim := by
      first | exact of_decide_eq_true rfl | (simp <;> fail "incompatible gather shapes")) :
    Tensor ⟨indicesShape, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.gather! input.raw dim indices.storage.raw)

/-- `input` with `src` written at `indices` along `dim`. -/
def scatter2d {batch seq k : Nat} {d : DType} {dev : Device}
    (input : Tensor ⟨#[batch, seq], d, dev⟩) (dim : Nat)
    (indices : Indices #[batch, k] (#[batch, seq].getD dim 0) dev) (src : Tensor ⟨#[batch, k], d, dev⟩)
    (_axis : dim = 1 ∨ (dim = 0 ∧ k ≤ seq) := by
      first | exact of_decide_eq_true rfl | (simp <;> fail "scatter axis out of range")) :
    Tensor ⟨#[batch, seq], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.scatter2d! input.raw dim indices.storage.raw src.raw)

/-- Cross entropy of each row of `logits` against its target class. -/
def crossEntropyNone {n c : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (logits : Tensor ⟨#[n, c], d, dev⟩) (targets : Indices #[n] c dev) : Tensor ⟨#[n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.crossEntropyNone! logits.raw targets.storage.raw)

/-- Mean cross entropy over a nonempty set of rows. -/
def crossEntropy {n c : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (logits : Tensor ⟨#[n, c], d, dev⟩) (targets : Indices #[n] c dev)
    (_rows : 0 < n := by first | exact of_decide_eq_true rfl | omega) : Tensor ⟨#[], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.crossEntropy! logits.raw targets.storage.raw)

/-- `input` with `src` added at `indices` along `dim`. -/
def scatterAdd {s t : Shape} {d : DType} {dev : Device}
    (input : Tensor ⟨s, d, dev⟩) (dim : Nat)
    (indices : Indices t (s.getD dim 0) dev) (src : Tensor ⟨t, d, dev⟩)
    (_h : Shape.ScatterAddCompatible s t dim := by
      first | exact of_decide_eq_true rfl | (simp <;> fail "incompatible scatter-add shapes")) :
    Tensor ⟨s, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.scatterAdd! input.raw dim indices.storage.raw src.raw)

end Tensor

end Tyr
