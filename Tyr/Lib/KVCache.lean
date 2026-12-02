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
def appendIO {batch heads headDim cap len t : Nat}
    (cache : KVCache (device := device) batch heads headDim cap len dtype)
    (k v : Tensor { device := device, shape := #[batch, heads, t, headDim], dtype := dtype })
    (fits : len + t ≤ cap) :
    IO (KVCache (device := device) batch heads headDim cap (len + t) dtype) := do
  pure { kStore := ← Data.copySliceIO cache.kStore 2 len k (by simp) (by simpa using fits)
         vStore := ← Data.copySliceIO cache.vStore 2 len v (by simp) (by simpa using fits)
         cap_pos := cache.cap_pos }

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

/-- `[batch, n, len + n]`: query `i` of a block at positions `[len, len + n)`
attends key `j` when `j ≤ len + i`. -/
private def blockMask (batch len n : Nat) (device : Device) :
    Tensor { device := device, shape := #[batch, n, len + n], dtype := .Int64 } :=
  let width := len + n
  let edges := Array.ofFn (n := n * width) fun e =>
    if e.val % width ≤ len + e.val / width then (1 : Int64) else 0
  let mask : Tensor ⟨#[n, width], .Int64, .CPU⟩ :=
    Tensor.fromInt64ArrayShaped edges #[n, width] (by simp [edges])
  ((mask.reshape #[1, n, width]).broadcastTo #[batch, n, width]).to device

/-- Attention of a block's `n` queries, at `heads` query heads, over a fixed
set of keys and values. -/
abbrev Attend (batch heads headDim n : Nat) (dtype : DType) :=
  Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } →
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype }

/-- The attention of a block at positions `[len, len + n)` over the cached
positions and the block itself, each query attending the positions up to its
own; the block's keys and values are written into the cache at `[len, len + n)`. -/
def attendWith {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (fits : len + n ≤ cap) :
    Attend (device := device) batch heads headDim n dtype ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  let ⟨kStore, vStore, capPos⟩ := cache
  let kStore := Tensor.sliceScatter kStore 2 len k (by simp) (by simpa using fits)
  let vStore := Tensor.sliceScatter vStore 2 len v (by simp) (by simpa using fits)
  let attend : Attend (device := device) batch heads headDim n dtype :=
    if len = 0 then
      fun q => Tensor.attentionGQA q k v true true (_heads := .ofDvd hkv)
    else
      let keys := kStore.slice 2 0 (len + n) (by simp) (by simpa using fits)
      let values := vStore.slice 2 0 (len + n) (by simp) (by simpa using fits)
      if n = 1 then
        fun q => Tensor.attentionGQAQKV q keys values false true (_heads := .ofDvd hkv)
      else
        let mask := blockMask batch len n device
        fun q => Tensor.attentionGQAMaskQKV q keys values mask true (_heads := .ofDvd hkv)
  (attend, ⟨kStore, vStore, capPos⟩)

/-- `attendWith` applied to the block's queries `q`. -/
def attend {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (q : Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype })
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (fits : len + n ≤ cap) :
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  let (attend, cache) := cache.attendWith hkv k v fits
  (attend q, cache)

/-- `attendWith` for a first block whose query `i` attends key `j` exactly when
`mask[b, i, j]` is nonzero. -/
def attendMaskedWith {batch heads kvHeads headDim cap n : Nat} {dm : DType} [DType.RealFloating dtype]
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
  (fun q => Tensor.attentionGQAMaskQKV q k v mask true (_heads := .ofDvd hkv), ⟨kStore, vStore, capPos⟩)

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
`(len + i - cap, len + i]`. -/
private def windowMask (batch cap len n : Nat) (device : Device) :
    Tensor { device := device, shape := #[batch, n, min len cap + n], dtype := .Int64 } :=
  let cached := min len cap
  let width := cached + n
  let edges := Array.ofFn (n := n * width) fun e =>
    let i := e.val / width
    let j := e.val % width
    let position := if j < cached then slotPosition cap len j else len + (j - cached)
    if position ≤ len + i ∧ len + i < position + cap then (1 : Int64) else 0
  let mask : Tensor ⟨#[n, width], .Int64, .CPU⟩ :=
    Tensor.fromInt64ArrayShaped edges #[n, width] (by simp [edges])
  ((mask.reshape #[1, n, width]).broadcastTo #[batch, n, width]).to device

/-- The attention of a block at positions `[len, len + n)` over a ring of `cap`
slots and the block itself, query `q` attending the positions in `(q - cap, q]`;
the block's keys and values are then written into the ring. -/
def attendWindowWith {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype }) :
    Attend (device := device) batch heads headDim n dtype ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  have capPos := cache.cap_pos
  if len = 0 then
    (fun q => Tensor.attentionWindow q k v true true cap (_heads := .ofDvd hkv), writeRing cache k v)
  else if n = 1 then
    let cache := writeRing cache k v
    let valid := min (len + n) cap
    let keys := cache.kStore.slice 2 0 valid (by simp) (by simp; omega)
    let values := cache.vStore.slice 2 0 valid (by simp) (by simp; omega)
    (fun q => Tensor.attentionGQAQKV q keys values false true (_heads := .ofDvd hkv), cache)
  else
    let cached := min len cap
    let keys := (Tensor.cat (cache.kStore.slice 2 0 cached (by simp) (by simp; omega)) k 2).reshape
      #[batch, kvHeads, cached + n, headDim]
    let values := (Tensor.cat (cache.vStore.slice 2 0 cached (by simp) (by simp; omega)) v 2).reshape
      #[batch, kvHeads, cached + n, headDim]
    let mask := windowMask batch cap len n device
    (fun q => Tensor.attentionGQAMaskQKV q keys values mask true (_heads := .ofDvd hkv), writeRing cache k v)

/-- `attendWindowWith` applied to the block's queries `q`. -/
def attendWindow {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (q : Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype })
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype }) :
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  let (attend, cache) := cache.attendWindowWith hkv k v
  (attend q, cache)

/-- `attendWindowWith` for a first block whose query `i` attends key `j` exactly
when `mask[b, i, j]` is nonzero. -/
def attendWindowMaskedWith {batch heads kvHeads headDim cap n : Nat} {dm : DType} [DType.RealFloating dtype]
    (cache : KVCache (device := device) batch kvHeads headDim cap 0 dtype)
    (hkv : kvHeads ∣ heads)
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (mask : Tensor { device := device, shape := #[batch, n, n], dtype := dm }) :
    Attend (device := device) batch heads headDim n dtype ×
    KVCache (device := device) batch kvHeads headDim cap (0 + n) dtype :=
  (fun q => Tensor.attentionGQAMaskQKV q k v mask true (_heads := .ofDvd hkv), writeRing cache k v)

end KVCache

end Tyr
