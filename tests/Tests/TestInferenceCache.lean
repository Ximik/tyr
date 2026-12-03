import Tyr.Core.Typed.Neural
import Tyr.Lib.Attention
import LeanTest
import Tests.Devices

namespace Tests.InferenceCache

open Tyr
open Tyr.Attention.GroupedQueryAttention

private def values {σ : StaticSpec} (t : Tensor σ) : Array UInt64 :=
  Tensor.toUInt64Array t.toInt64

private def token (x : Float) : Tensor { shape := #[1, 1, 1, 2], dtype := .BFloat16, device := .CPU } :=
  (Tensor.full #[1, 1, 1, 2] x).toBFloat16

private def alloc (cap : Nat) (h : 0 < cap := by decide) : IO (KVCache (device := .CPU) 1 1 2 cap 0 .BFloat16) :=
  KVCache.allocIO 1 1 2 cap .CPU .BFloat16 h

@[test] def testInferenceCloneChecksMetadataAndOwnsStorage : IO Unit := do
  let src := Tensor.full #[2] 3
  let copy ← Data.cloneInferenceIO src
  let copy ← Tensor.copyInto copy (Tensor.full #[2] 7)
  LeanTest.assertEqual (src.toFloatArray) #[3, 3]
    "Writing an inference clone must not mutate its source"
  LeanTest.assertEqual (copy.toFloatArray) #[7, 7]

@[test] def testInferenceCacheAllocationsAreIndependent : IO Unit := do
  let first ← alloc 4
  let untouched ← alloc 4
  let cache := first.append (token 3) (token 7) (by decide)
  LeanTest.assertEqual (values cache.kStore) #[3, 3, 0, 0, 0, 0, 0, 0]
    "Key writes must survive a different value write"
  LeanTest.assertEqual (values cache.vStore) #[7, 7, 0, 0, 0, 0, 0, 0]
    "K/V use independent storage"
  LeanTest.assertEqual (values untouched.kStore) (Array.replicate 8 0)
    "Repeated allocations do not share storage"
  let cache := cache.append (token 11) (token 13) (by decide)
  LeanTest.assertEqual (values cache.kStore) #[3, 3, 11, 11, 0, 0, 0, 0]
    "Ordered appends preserve preceding key slots"
  LeanTest.assertEqual (values cache.vStore) #[7, 7, 13, 13, 0, 0, 0, 0]
    "Ordered appends preserve preceding value slots"

@[test] def testInferenceCacheWritesInPlaceUnlessRetained : IO Unit := do
  let before ← Data.valueUpdateCopies
  let cache := (← alloc 2).append (token 3) (token 5) (by decide)
  LeanTest.assertEqual (values cache.vStore) #[5, 5, 0, 0]
  let afterUnique ← Data.valueUpdateCopies
  LeanTest.assertEqual (afterUnique.count - before.count) 0 "A cache held once is written in place"
  let retained ← IO.mkRef cache
  let updated := cache.append (token 7) (token 9) (by decide)
  LeanTest.assertEqual (values updated.vStore) #[5, 5, 9, 9]
  let afterRetained ← Data.valueUpdateCopies
  LeanTest.assertEqual (values (← retained.get).vStore) #[5, 5, 0, 0]
  LeanTest.assertEqual (afterRetained.count - afterUnique.count) 2
    "A retained cache is copied once per store (K and V)"

@[test] def testInferenceCacheAppendPreservesRetainedCacheAndViews : IO Unit := do
  let original := (← alloc 2).append (token 3) (token 5) (by decide)
  let (_, view) := original.lastKV 1 (by decide) (by decide)
  let updated := original.append (token 7) (token 9) (by decide)
  LeanTest.assertEqual (values updated.vStore) #[5, 5, 9, 9]
  LeanTest.assertEqual (values original.vStore) #[5, 5, 0, 0]
    "Appending must preserve the retained cache"
  LeanTest.assertEqual (values view) #[5, 5]
    "Appending must preserve previously exposed cache views"
  let (keys, _) := updated.lastKV 1 (by decide) (by decide)
  LeanTest.assertEqual (values keys) #[7, 7] "The last positions are the latest writes"

@[test] def testInferenceCacheExpandedRowsAreIndependent : IO Unit := do
  let source := (← alloc 2).append (token 3) (token 5) (by decide)
  let rows ← source.expandBatchIO 2
  LeanTest.assertEqual (values rows.kStore) #[3, 3, 0, 0, 3, 3, 0, 0] "Every row copies the source row"
  let rows := rows.append ((Tensor.cat (token 7) (token 11) 0)) ((Tensor.cat (token 9) (token 13) 0)) (by decide)
  LeanTest.assertEqual (values rows.kStore) #[3, 3, 7, 7, 3, 3, 11, 11]
    "Rows of an expanded cache take separate writes"
  LeanTest.assertEqual (values source.kStore) #[3, 3, 0, 0]
    "Writing the expanded cache must not mutate its source"


private def series (shape : Shape) (phase : Float) :
    IO (Tensor { shape := shape, dtype := .Float32, device := .CPU }) :=
  IO.ofExcept (Tensor.fromFloatArrayAs?
    (Array.ofFn (n := Shape.numel shape) fun i => Float.sin (i.val.toFloat * 0.37 + phase)) shape)

private def assertClose {σ : StaticSpec} (actual expected : Tensor σ) (what : String) : IO Unit := do
  let a := actual.toFloatArray
  let e := expected.toFloatArray
  LeanTest.assertEqual a.size e.size what
  for i in [:a.size] do
    LeanTest.assertTrue (Float.abs (a[i]! - e[i]!) < 1e-5) s!"{what}: index {i}"

/-- A ring of 3 slots over 9 positions, filled by a block into the empty ring,
single positions, and a block longer than the ring on top of it, gives the
windowed attention of the whole sequence. -/
@[test] def testRingCacheMatchesWindowedAttention : IO Unit := do
  let q ← series #[1, 2, 9, 4] 0.1
  let k ← series #[1, 1, 9, 4] 1.3
  let v ← series #[1, 1, 9, 4] 2.9
  let full := Tensor.attentionWindow q k v true true 3 (_heads := .ofDvd (by decide))
  let cache ← KVCache.allocIO 1 1 4 3 .CPU .Float32 (by decide)
  let block (start n : Nat) (h : start + n ≤ 9 := by decide) :
      Tensor { shape := #[1, 2, n, 4], dtype := .Float32, device := .CPU } ×
      Tensor { shape := #[1, 1, n, 4], dtype := .Float32, device := .CPU } ×
      Tensor { shape := #[1, 1, n, 4], dtype := .Float32, device := .CPU } :=
    (q.slice 2 start n, k.slice 2 start n, v.slice 2 start n)
  let check (start n : Nat) (out : Tensor { shape := #[1, 2, n, 4], dtype := .Float32, device := .CPU })
      (h : start + n ≤ 9 := by decide) : IO Unit :=
    assertClose out (full.slice 2 start n) s!"positions {start}..{start + n}"
  let (q0, k0, v0) := block 0 2
  let (out, cache) := cache.attendWindow (by decide) q0 k0 v0
  check 0 2 out
  let (q1, k1, v1) := block 2 1
  let (out, cache) := cache.attendWindow (by decide) q1 k1 v1
  check 2 1 out
  let (q2, k2, v2) := block 3 1
  let (out, cache) := cache.attendWindow (by decide) q2 k2 v2
  check 3 1 out
  let (q3, k3, v3) := block 4 4
  let (out, cache) := cache.attendWindow (by decide) q3 k3 v3
  check 4 4 out
  let (q4, k4, v4) := block 8 1
  let (out, _) := cache.attendWindow (by decide) q4 k4 v4
  check 8 1 out

/-- The last row of a batch padded on the left by 2 attends as the same row
alone, through a full cache and through a ring of 3 slots, over a first block,
a block after it and single positions. -/
@[test] def testPaddedRowAttendsAsAlone : IO Unit := do
  let q ← series #[2, 2, 7, 4] 0.1
  let k ← series #[2, 1, 7, 4] 1.3
  let v ← series #[2, 1, 7, 4] 2.9
  let pad : KVCache.Padding 2 := #v[0, 2]
  let alone {h : Nat} (t : Tensor { shape := #[2, h, 7, 4], dtype := .Float32, device := .CPU }) :
      Tensor { shape := #[1, h, 5, 4], dtype := .Float32, device := .CPU } :=
    (t.slice 0 1 1).slice 2 2 5
  let fullAlone := Tensor.attentionGQA (alone q) (alone k) (alone v) true true (_heads := .ofDvd (by decide))
  let windowAlone := Tensor.attentionWindow (alone q) (alone k) (alone v) true true 3 (_heads := .ofDvd (by decide))
  let block (start n : Nat) (h : start + n ≤ 7 := by decide) :
      Tensor { shape := #[2, 2, n, 4], dtype := .Float32, device := .CPU } ×
      Tensor { shape := #[2, 1, n, 4], dtype := .Float32, device := .CPU } ×
      Tensor { shape := #[2, 1, n, 4], dtype := .Float32, device := .CPU } :=
    (q.slice 2 start n, k.slice 2 start n, v.slice 2 start n)
  -- Row 1 of `out`, a block at `[start, start + n)`, from position `start + skip`
  -- on, against the row alone at those positions less 2.
  let check (expected : Tensor { shape := #[1, 2, 5, 4], dtype := .Float32, device := .CPU })
      (start n skip : Nat) (out : Tensor { shape := #[2, 2, n, 4], dtype := .Float32, device := .CPU })
      (h : skip ≤ n ∧ 2 ≤ start + skip ∧ start + n ≤ 7 := by decide) (what : String) : IO Unit :=
    assertClose (((out.slice 0 1 1).slice 2 skip (n - skip)) : Tensor { shape := #[1, 2, n - skip, 4], dtype := .Float32, device := .CPU })
      (expected.slice 2 (start + skip - 2) (n - skip) (by simp) (by simp; omega)) what
  let full ← KVCache.allocIO 2 1 4 7 .CPU .Float32 (by decide)
  let ring ← KVCache.allocIO 2 1 4 3 .CPU .Float32 (by decide)
  let (q0, k0, v0) := block 0 4
  let (out, full) := full.attend (by decide) q0 k0 v0 (by decide) pad
  check fullAlone 0 4 2 out (what := "full, first block")
  let (wout, ring) := ring.attendWindow (by decide) q0 k0 v0 pad
  check windowAlone 0 4 2 wout (what := "ring, first block")
  let (q1, k1, v1) := block 4 2
  let (out, full) := full.attend (by decide) q1 k1 v1 (by decide) pad
  check fullAlone 4 2 0 out (what := "full, second block")
  let (wout, ring) := ring.attendWindow (by decide) q1 k1 v1 pad
  check windowAlone 4 2 0 wout (what := "ring, second block")
  let (q2, k2, v2) := block 6 1
  let (out, _) := full.attend (by decide) q2 k2 v2 (by decide) pad
  check fullAlone 6 1 0 out (what := "full, single position")
  let (wout, _) := ring.attendWindow (by decide) q2 k2 v2 pad
  check windowAlone 6 1 0 wout (what := "ring, single position")

end Tests.InferenceCache
