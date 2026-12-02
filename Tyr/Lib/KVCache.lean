import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Inplace

/-!
# Key/value caches

`KVCache batch heads headDim cap len dtype` holds the keys and values of one
attention layer in buffers of capacity `cap`, of which positions `[0, len)` are
filled. Keys are stored as attention reads them, after any rotary embedding.

Each operation consumes the cache it is given, so a cache that nothing else
references is written in place.
-/

namespace Tyr

variable {device : Device}

structure KVCache (batch heads headDim cap len : Nat) (dtype : DType := .Float32) where
  kStore : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype }
  vStore : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype }
  cap_pos : 0 < cap
  len_le : len ≤ cap

namespace KVCache

variable {dtype : DType}

/-- An empty cache of capacity `cap`; Lean may share these zeros with other
equal values, so a cache written in place comes from `allocIO`. -/
def init {batch heads headDim : Nat} (cap : Nat) (device : Device := Device.CPU)
    (dtype : DType := .Float32) [DType.ConstantSupported dtype device] (h : 0 < cap := by omega) :
    KVCache (device := device) batch heads headDim cap 0 dtype :=
  let zeros : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype } :=
    Tensor.zerosFor ⟨#[batch, heads, cap, headDim], dtype, device⟩
  { kStore := zeros, vStore := zeros, cap_pos := h, len_le := Nat.zero_le _ }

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
         cap_pos := cache.cap_pos, len_le := fits }

/-- The keys and values of the last `n` filled positions. -/
def lastKV {batch heads headDim cap len : Nat}
    (cache : KVCache (device := device) batch heads headDim cap len dtype) (n : Nat) (h : n ≤ len) :
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } ×
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } :=
  have := cache.len_le
  (cache.kStore.slice 2 (len - n) n (by simp) (by simp; omega),
   cache.vStore.slice 2 (len - n) n (by simp) (by simp; omega))

/-- A cache of `n` rows, each a copy of `cache`'s one row. -/
def expandBatchIO {heads headDim cap len : Nat}
    (cache : KVCache (device := device) 1 heads headDim cap len dtype) (n : Nat) :
    IO (KVCache (device := device) n heads headDim cap len dtype) := do
  let grow (t : Tensor { device := device, shape := #[1, heads, cap, headDim], dtype := dtype }) :=
    Data.cloneInferenceIO (t.broadcastTo #[n, heads, cap, headDim])
  pure { kStore := ← grow cache.kStore, vStore := ← grow cache.vStore,
         cap_pos := cache.cap_pos, len_le := cache.len_le }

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

/-- Attention of a block of `n` queries at positions `[len, len + n)` over the
cached positions and the block itself, each query attending the positions up
to its own; the block's keys and values are written into the cache at
`[len, len + n)`. -/
def attend {batch heads kvHeads headDim cap len n : Nat} [DType.RealFloating dtype]
    (cache : KVCache (device := device) batch kvHeads headDim cap len dtype)
    (hkv : kvHeads ∣ heads)
    (q : Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype })
    (k v : Tensor { device := device, shape := #[batch, kvHeads, n, headDim], dtype := dtype })
    (fits : len + n ≤ cap) :
    Tensor { device := device, shape := #[batch, heads, n, headDim], dtype := dtype } ×
    KVCache (device := device) batch kvHeads headDim cap (len + n) dtype :=
  let ⟨kStore, vStore, capPos, _⟩ := cache
  let kStore := Tensor.sliceScatter kStore 2 len k (by simp) (by simpa using fits)
  let vStore := Tensor.sliceScatter vStore 2 len v (by simp) (by simpa using fits)
  let out :=
    if len = 0 then
      Tensor.attentionGQA q k v true true (_heads := .ofDvd hkv)
    else
      let keys := kStore.slice 2 0 (len + n) (by simp) (by simpa using fits)
      let values := vStore.slice 2 0 (len + n) (by simp) (by simpa using fits)
      if n = 1 then
        Tensor.attentionGQAQKV q keys values false true (_heads := .ofDvd hkv)
      else
        Tensor.attentionGQAMaskQKV q keys values (blockMask batch len n device) true
          (_heads := .ofDvd hkv)
  (out, ⟨kStore, vStore, capPos, fits⟩)

end KVCache

end Tyr
