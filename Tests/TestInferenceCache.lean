import Tyr.Core.Typed.Neural
import Tyr.Lib.Attention
import LeanTest
import Tests.Devices

namespace Tests.InferenceCache

open Tyr
open Tyr.Attention.GroupedQueryAttention

private def values {σ : StaticSpec} (t : Tensor σ) : IO (Array UInt64) :=
  Tensor.toUInt64Array t.toInt64

private def token (x : Float) : Tensor { shape := #[1, 1, 1, 2], dtype := .BFloat16, device := .CPU } :=
  (Tensor.full #[1, 1, 1, 2] x).toBFloat16

private def alloc (cap : Nat) (h : 0 < cap := by decide) : IO (KVCache (device := .CPU) 1 1 2 cap 0 .BFloat16) :=
  KVCache.allocIO 1 1 2 cap .CPU .BFloat16 h

@[test] def testInferenceCloneChecksMetadataAndOwnsStorage : IO Unit := do
  let src := Tensor.full #[2] 3
  let copy ← Data.cloneInferenceIO src
  let copy ← Tensor.copyInto copy (Tensor.full #[2] 7)
  LeanTest.assertEqual (← src.toFloatArray) #[3, 3]
    "Writing an inference clone must not mutate its source"
  LeanTest.assertEqual (← copy.toFloatArray) #[7, 7]

@[test] def testInferenceCacheAllocationsAreIndependent : IO Unit := do
  let first ← alloc 4
  let untouched ← alloc 4
  let cache ← first.appendIO (token 3) (token 7) (by decide)
  LeanTest.assertEqual (← values cache.kStore) #[3, 3, 0, 0, 0, 0, 0, 0]
    "Key writes must survive a different value write"
  LeanTest.assertEqual (← values cache.vStore) #[7, 7, 0, 0, 0, 0, 0, 0]
    "K/V use independent storage"
  LeanTest.assertEqual (← values untouched.kStore) (Array.replicate 8 0)
    "Repeated allocations do not share storage"
  let cache ← cache.appendIO (token 11) (token 13) (by decide)
  LeanTest.assertEqual (← values cache.kStore) #[3, 3, 11, 11, 0, 0, 0, 0]
    "Ordered appends preserve preceding key slots"
  LeanTest.assertEqual (← values cache.vStore) #[7, 7, 13, 13, 0, 0, 0, 0]
    "Ordered appends preserve preceding value slots"

@[test] def testInferenceCacheAppendPreservesRetainedCacheAndViews : IO Unit := do
  let original ← (← alloc 2).appendIO (token 3) (token 5) (by decide)
  let (_, view) := original.lastKV 1 (by decide)
  let updated ← original.appendIO (token 7) (token 9) (by decide)
  LeanTest.assertEqual (← values updated.vStore) #[5, 5, 9, 9]
  LeanTest.assertEqual (← values original.vStore) #[5, 5, 0, 0]
    "Appending must preserve the retained cache"
  LeanTest.assertEqual (← values view) #[5, 5]
    "Appending must preserve previously exposed cache views"
  let (keys, _) := updated.lastKV 1 (by decide)
  LeanTest.assertEqual (← values keys) #[7, 7] "The last positions are the latest writes"

@[test] def testInferenceCacheExpandedRowsAreIndependent : IO Unit := do
  let source ← (← alloc 2).appendIO (token 3) (token 5) (by decide)
  let rows ← source.expandBatchIO 2
  LeanTest.assertEqual (← values rows.kStore) #[3, 3, 0, 0, 3, 3, 0, 0] "Every row copies the source row"
  let rows ← rows.appendIO ((Tensor.cat (token 7) (token 11) 0)) ((Tensor.cat (token 9) (token 13) 0)) (by decide)
  LeanTest.assertEqual (← values rows.kStore) #[3, 3, 7, 7, 3, 3, 11, 11]
    "Rows of an expanded cache take separate writes"
  LeanTest.assertEqual (← values source.kStore) #[3, 3, 0, 0]
    "Writing the expanded cache must not mutate its source"

end Tests.InferenceCache
