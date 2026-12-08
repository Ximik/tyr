import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Inplace

/-!
# Key/value caches

`KVCache batch heads headDim cap len dtype` holds the keys and values of one
attention layer after `len` positions, in buffers of `cap` slots. Keys are
stored as attention reads them, after any rotary embedding.

A cache used with `attend` never wraps: its operations require `len ≤ cap`, and
position `p` is slot `p`. A cache used with `attendWindow` is a ring: position
`p` is slot `p % cap`, so it holds the last `min len cap` positions, and a query
at position `q` attends the positions in `(q - cap, q]`. After the ring wraps,
slots are not in position order; attention does not depend on the order of its
keys, so only the masks of multi-position blocks track positions.

Each operation consumes the cache it is given, so a cache that nothing else
references is written in place.
-/

namespace Tyr

variable {device : Device}

structure KVCache (batch heads headDim cap len : Nat) (dtype : DType := .Float32) where
  private mk ::
  kStore : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype }
  vStore : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype }
  cap_pos : 0 < cap

namespace KVCache

variable {dtype : DType}

/-- An empty cache of capacity `cap`; Lean may share these zeros with other
equal values, so a cache written in place comes from `allocIO`. -/
def init {batch heads headDim : Nat} (cap : Nat) (device : Device := Device.CPU)
    (dtype : DType := .Float32) [DType.ConstantSupported dtype device] (h : 0 < cap := by omega) :
    KVCache (device := device) batch heads headDim cap 0 dtype :=
  let zeros : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype } :=
    Tensor.zerosFor ⟨#[batch, heads, cap, headDim], dtype, device⟩
  { kStore := zeros, vStore := zeros, cap_pos := h }

/-- An empty cache of capacity `cap` with its own storage. -/
def allocIO (batch heads headDim cap : Nat) (device : Device) (dtype : DType)
    [DType.ConstantSupported dtype device] (h : 0 < cap) :
    IO (KVCache (device := device) batch heads headDim cap 0 dtype) := do
  let template := init (batch := batch) (heads := heads) (headDim := headDim) cap device dtype h
  pure { template with kStore := ← Data.cloneInferenceIO template.kStore,
                       vStore := ← Data.cloneInferenceIO template.vStore }

/-- `cache` with `k` and `v` written at positions `[len, len + t)`. -/
def append {batch heads headDim cap len t : Nat}
    (cache : KVCache (device := device) batch heads headDim cap len dtype)
    (k v : Tensor { device := device, shape := #[batch, heads, t, headDim], dtype := dtype })
    (fits : len + t ≤ cap) :
    KVCache (device := device) batch heads headDim cap (len + t) dtype :=
  let ⟨kStore, vStore, capPos⟩ := cache
  ⟨Tensor.sliceScatter kStore 2 len k (by simp) (by simpa using fits),
   Tensor.sliceScatter vStore 2 len v (by simp) (by simpa using fits), capPos⟩

/-- The keys and values of the last `n` filled positions. -/
def lastKV {batch heads headDim cap len : Nat}
    (cache : KVCache (device := device) batch heads headDim cap len dtype) (n : Nat) (h : n ≤ len)
    (fits : len ≤ cap) :
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } ×
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } :=
  (cache.kStore.slice 2 (len - n) n (by simp) (by simp; omega),
   cache.vStore.slice 2 (len - n) n (by simp) (by simp; omega))

/-- A cache of `n` rows, each a copy of `cache`'s one row. -/
def expandBatchIO {heads headDim cap len : Nat}
    (cache : KVCache (device := device) 1 heads headDim cap len dtype) (n : Nat) :
    IO (KVCache (device := device) n heads headDim cap len dtype) := do
  let grow (t : Tensor { device := device, shape := #[1, heads, cap, headDim], dtype := dtype }) :=
    Data.cloneInferenceIO (t.broadcastTo #[n, heads, cap, headDim])
  pure { kStore := ← grow cache.kStore, vStore := ← grow cache.vStore,
         cap_pos := cache.cap_pos }

/-- The cache with its buffers detached from autograd. -/
def detach {batch heads headDim cap len : Nat}
    (cache : KVCache (device := device) batch heads headDim cap len dtype) :
    KVCache (device := device) batch heads headDim cap len dtype :=
  { cache with kStore := cache.kStore.detach, vStore := cache.vStore.detach }

/-- Rows of a batch padded on the left to a common width: row `b` holds no
token at its first `pad[b]` positions. -/
abbrev Padding (batch : Nat) := Vector Nat batch

/-- Whether a query at position `q` of row `b` attends position `p`, its window
and causality aside: `p` holds a token of the row, or is `q` itself, so that a
query at a padded position has a key. -/
private def admits {batch : Nat} (pad : Padding batch) (b : Fin batch) (q p : Nat) : Bool :=
  pad[b] ≤ p || p == q

/-- `[batch, n, width]`, 1 where `edge b i j` holds. -/
private def maskOf (batch n width : Nat) (device : Device) (edge : Fin batch → Nat → Nat → Bool) :
    Tensor { device := device, shape := #[batch, n, width], dtype := .Int64 } :=
  let edges := Array.ofFn (n := batch * (n * width)) fun e =>
    let b : Fin batch := ⟨e.val / (n * width), Nat.div_lt_of_lt_mul (by have h := e.isLt; simp only [Nat.mul_comm batch] at h; exact h)⟩
    if edge b (e.val % (n * width) / width) (e.val % width) then (1 : Int64) else 0
  (Tensor.fromInt64ArrayShaped edges #[batch, n, width] (by simp [edges, Nat.mul_assoc])).to device

/-- `maskOf` for an edge that does not depend on the row. -/
private def rowMaskOf (batch n width : Nat) (device : Device) (edge : Nat → Nat → Bool) :
    Tensor { device := device, shape := #[batch, n, width], dtype := .Int64 } :=
  ((maskOf 1 n width .CPU fun _ i j => edge i j).broadcastTo #[batch, n, width]).to device

/-- `[batch, n]`: 1 at the positions of a row's first `n` that hold a token. -/
def Padding.tokens {batch : Nat} (pad : Padding batch) (n : Nat) (device : Device) :
    Tensor { device := device, shape := #[batch, n], dtype := .Int64 } :=
  (maskOf batch 1 n device fun b _ j => pad[b] ≤ j).reshape #[batch, n]

/-- `[batch, n, len + n]`: query `i` of a block at positions `[len, len + n)`
attends key `j` when `j ≤ len + i` and `pad` admits it. -/
private def blockMask (batch len n : Nat) (device : Device) (pad : Option (Padding batch)) :
    Tensor { device := device, shape := #[batch, n, len + n], dtype := .Int64 } :=
  match pad with
  | none => rowMaskOf batch n (len + n) device fun i j => j ≤ len + i
  | some pad => maskOf batch n (len + n) device fun b i j => j ≤ len + i && admits pad b (len + i) j

/-- Attention of a block's `n` queries, at `heads` query heads, over a fixed
set of keys and values. -/
abbrev Attend (batch heads headDim n : Nat) (dtype : DType) :=
  Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } →
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype }

/-- The attention of a block at positions `[len, len + n)` over the cached
positions and the block itself, each query attending the positions up to its
own; the block's keys and values are written into the cache at `[len, len + n)`. -/
def attendWith {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype] [NeZero heads]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (fits : len + n ≤ cap) (pad : Option (Padding batch) := none) :
    Attend (device := device) batch heads headDim n dtype ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  let ⟨kStore, vStore, capPos⟩ := cache
  let kStore := Tensor.sliceScatter kStore 2 len k (by simp) (by simpa using fits)
  let vStore := Tensor.sliceScatter vStore 2 len v (by simp) (by simpa using fits)
  let attend : Attend (device := device) batch heads headDim n dtype :=
    if len = 0 ∧ pad.isNone then
      fun q => Tensor.attentionGQA q k v true (hkv := hkv)
    else
      let keys := kStore.slice 2 0 (len + n) (by simp) (by simpa using fits)
      let values := vStore.slice 2 0 (len + n) (by simp) (by simpa using fits)
      if n = 1 ∧ pad.isNone then
        fun q => Tensor.attentionGQAQKV q keys values false (hkv := hkv)
      else
        let mask := blockMask batch len n device pad
        fun q => Tensor.attentionGQAMaskQKV q keys values mask (hkv := hkv)
  (attend, ⟨kStore, vStore, capPos⟩)

/-- `attendWith` applied to the block's queries `q`. -/
def attend {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype] [NeZero heads]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (q : Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype })
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (fits : len + n ≤ cap) (pad : Option (Padding batch) := none) :
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  let (attend, cache) := cache.attendWith hkv k v fits pad
  (attend q, cache)

/-- `attendWith` for a first block whose query `i` attends key `j` exactly when
`mask[b, i, j]` is nonzero. -/
def attendMaskedWith {batch heads kvHeads headDim cap n : Nat} {dm : DType} [DType.RealFloating dtype] [NeZero heads]
    (cache : KVCache (device := device) batch kvHeads headDim cap 0 dtype)
    (hkv : kvHeads ∣ heads)
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (mask : Tensor { device := device, shape := #[batch, n, n], dtype := dm })
    (fits : n ≤ cap) :
    Attend (device := device) batch heads headDim n dtype ×
    KVCache (device := device) batch kvHeads headDim cap (0 + n) dtype :=
  let ⟨kStore, vStore, capPos⟩ := cache
  let kStore := Tensor.sliceScatter kStore 2 0 k (by simp) (by simpa using fits)
  let vStore := Tensor.sliceScatter vStore 2 0 v (by simp) (by simpa using fits)
  (fun q => Tensor.attentionGQAMaskQKV q k v mask (hkv := hkv), ⟨kStore, vStore, capPos⟩)

/-- `cache` with positions `[len, len + n)` written to slot `p % cap` each; of a
block longer than the ring only its last `cap` positions remain. -/
private def writeRing {batch heads headDim cap len n : Nat}
    (cache : KVCache (device := device) batch heads headDim cap len dtype)
    (k v : Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype }) :
    KVCache (device := device) batch heads headDim cap (len + n) dtype :=
  let ⟨kStore, vStore, capPos⟩ := cache
  let keep := min n cap
  have hkeep : keep = min n cap := rfl
  let skip := n - keep
  have hskip : skip = n - keep := rfl
  let r := (len + skip) % cap
  have hr : r < cap := Nat.mod_lt _ capPos
  let first := min keep (cap - r)
  have hfirst : first = min keep (cap - r) := rfl
  let rest := keep - first
  have hrest : rest = keep - first := rfl
  let write (store : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype })
      (src : Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype }) :
      Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype } :=
    let head : Tensor { device := device, shape := #[batch, heads, first, headDim], dtype := dtype } :=
      src.slice 2 skip first (by simp) (by simp; omega)
    let store := Tensor.sliceScatter store 2 r head (by simp) (by simp; omega)
    if rest = 0 then store else
      let tail : Tensor { device := device, shape := #[batch, heads, rest, headDim], dtype := dtype } :=
        src.slice 2 (skip + first) rest (by simp) (by simp; omega)
      Tensor.sliceScatter store 2 0 tail (by simp) (by simp; omega)
  ⟨write kStore k, write vStore v, capPos⟩

/-- The position held by slot `s` of a ring of `cap` slots after `len` positions. -/
private def slotPosition (cap len s : Nat) : Nat :=
  if len ≤ cap then s else (len - cap) + (s + cap - (len - cap) % cap) % cap

/-- `[batch, n, min len cap + n]`: query `i` of a block at positions
`[len, len + n)` attends the ring's slot `j` (first `min len cap` keys) or the
block's position `j` (last `n` keys) when that position lies in
`(len + i - cap, len + i]` and `pad` admits it. -/
private def windowMask (batch cap len n : Nat) (device : Device) (pad : Option (Padding batch)) :
    Tensor { device := device, shape := #[batch, n, min len cap + n], dtype := .Int64 } :=
  let cached := min len cap
  let position (j : Nat) := if j < cached then slotPosition cap len j else len + (j - cached)
  let inWindow (i j : Nat) := position j ≤ len + i && len + i < position j + cap
  match pad with
  | none => rowMaskOf batch n (cached + n) device inWindow
  | some pad => maskOf batch n (cached + n) device fun b i j => inWindow i j && admits pad b (len + i) (position j)

/-- The attention of a block at positions `[len, len + n)` over a ring of `cap`
slots and the block itself, query `q` attending the positions in `(q - cap, q]`;
the block's keys and values are then written into the ring. -/
def attendWindowWith {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype] [NeZero heads]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (pad : Option (Padding batch) := none) :
    Attend (device := device) batch heads headDim n dtype ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  have capPos := cache.cap_pos
  if len = 0 ∧ pad.isNone then
    (fun q => Tensor.attentionWindow q k v cap (hkv := hkv), writeRing cache k v)
  else if n = 1 then
    let cache := writeRing cache k v
    let valid := min (len + n) cap
    let keys := cache.kStore.slice 2 0 valid (by simp) (by simp; omega)
    let values := cache.vStore.slice 2 0 valid (by simp) (by simp; omega)
    match pad with
    | none => (fun q => Tensor.attentionGQAQKV q keys values false (hkv := hkv), cache)
    | some pad =>
      let mask := maskOf batch n valid device fun b _ s => admits pad b len (slotPosition cap (len + 1) s)
      (fun q => Tensor.attentionGQAMaskQKV q keys values mask (hkv := hkv), cache)
  else
    let cached := min len cap
    let keys := (Tensor.cat (cache.kStore.slice 2 0 cached (by simp) (by simp; omega)) k 2).reshape
      #[batch, kvHeads, cached + n, headDim]
    let values := (Tensor.cat (cache.vStore.slice 2 0 cached (by simp) (by simp; omega)) v 2).reshape
      #[batch, kvHeads, cached + n, headDim]
    let mask := windowMask batch cap len n device pad
    (fun q => Tensor.attentionGQAMaskQKV q keys values mask (hkv := hkv), writeRing cache k v)

/-- `attendWindowWith` applied to the block's queries `q`. -/
def attendWindow {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype] [NeZero heads]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (q : Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype })
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (pad : Option (Padding batch) := none) :
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  let (attend, cache) := cache.attendWindowWith hkv k v pad
  (attend q, cache)

/-- `attendWindowWith` for a first block whose query `i` attends key `j` exactly
when `mask[b, i, j]` is nonzero. -/
def attendWindowMaskedWith {batch heads kvHeads headDim cap n : Nat} {dm : DType} [DType.RealFloating dtype] [NeZero heads]
    (cache : KVCache (device := device) batch kvHeads headDim cap 0 dtype)
    (hkv : kvHeads ∣ heads)
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (mask : Tensor { device := device, shape := #[batch, n, n], dtype := dm }) :
    Attend (device := device) batch heads headDim n dtype ×
    KVCache (device := device) batch kvHeads headDim cap (0 + n) dtype :=
  (fun q => Tensor.attentionGQAMaskQKV q k v mask (hkv := hkv), writeRing cache k v)

end KVCache

end Tyr
