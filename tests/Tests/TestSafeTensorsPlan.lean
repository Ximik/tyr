import LeanTest
import Tests.Assertions
import Tyr.Lib.Checkpoint.Plan
import Tyr.Core.Typed.Inplace

/-! The SafeTensors container as Tyr writes and reads it, and plans run
against it. -/

namespace Tests.SafeTensorsPlan

open Tyr
open Tyr.SafeTensors (Source)
open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

private def u64 (n : Nat) : ByteArray :=
  ⟨(List.range 8).toArray.map fun i => (n >>> (8 * i)).toUInt8⟩

/-- A SafeTensors file from a header text and a data section, unchecked. -/
private def writeRaw (path : System.FilePath) (header : String) (data : ByteArray) : IO Unit :=
  IO.FS.writeBinFile path (u64 header.utf8ByteSize ++ header.toUTF8 ++ data)

private def wEntry : String × RawTensor := ("w", ((Tensor.fromFloatArray #[1, 2, 3, 4]).reshape #[2, 2]).raw)
private def idsEntry : String × RawTensor := ("ids", (Tensor.fromInt64Array #[7, 3]).raw)

private def mixed : Array (String × RawTensor) :=
  #[("flag", (Tensor.fromFloatArray #[1, 0, 1]).castDType .Bool |>.raw),
    ("half", (Tensor.fromFloatArray #[1.5, -2, 4]).castDType .BFloat16 |>.raw),
    idsEntry, wEntry]

/-- Tensors whose byte sizes are multiples of 64, in every element width. -/
private def blocks : Array (String × RawTensor) :=
  #[("b8", (Tensor.fromFloatArray ((Array.range 64).map fun i => (i % 2).toFloat)).castDType .Bool |>.raw),
    ("h16", (Tensor.fromFloatArray ((Array.range 32).map (·.toFloat))).castDType .BFloat16 |>.raw),
    ("f32", (Tensor.fromFloatArray ((Array.range 16).map (·.toFloat))).raw),
    ("i64", (Tensor.fromInt64Array ((Array.range 8).map fun i => i.toInt64)).raw)]

/-- Every tensor Tyr writes reads back with its dtype and values, whatever its
element width and position in the file. -/
@[test] def testWrittenTensorsReadBack : IO Unit := IO.FS.withTempDir fun dir => do
  let path := (dir / "blocks.safetensors").toString
  let written := mixed ++ blocks
  RawTensor.saveSafeTensors path written
  let src ← Source.open path
  let all ← RawTensor.safeTensorsLoad ((written.map (·.1)).filterMap (src.tensors[·]?) |>.map .exact) .CPU
  for ((_, expected), actual) in written.zip all do
    LeanTest.assertEqual actual.dtype expected.dtype
    LeanTest.assertEqual (actual.castDType! .Float32).toFloatArray (expected.castDType! .Float32).toFloatArray

/-- A tensor whose bytes do not start at a 64-byte boundary reads back with its
values. -/
@[test] def testUnalignedTensorIsCopied : IO Unit := IO.FS.withTempDir fun dir => do
  let path := dir / "unaligned.safetensors"
  let header := "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[1,5]}}"
  -- Padded so the data starts at a multiple of 4; `b` then starts one byte later.
  let header := header.pushn ' ' ((4 - (8 + header.utf8ByteSize) % 4) % 4)
  writeRaw path header (ByteArray.mk #[9, 0, 0, 192, 63])
  let src ← Source.open path.toString
  let some b := src.tensors["b"]? | LeanTest.fail "no b"
  let loaded ← RawTensor.safeTensorsLoad #[.exact b] .CPU
  LeanTest.assertEqual (loaded.map (·.toFloatArray)) #[#[1.5]]

/-- The tensor `name` of the file at `path`, read on the CPU. Returned out of
the array it was read into, it is the only reference to its value. -/
private def readOne (path : System.FilePath) (name : String) : IO RawTensor := do
  let some stored := (← Source.open path).tensors[name]? | throw <| IO.userError s!"no {name}"
  let some tensor := (← RawTensor.safeTensorsLoad #[.exact stored] .CPU).back?
    | throw <| IO.userError "one tensor expected"
  return tensor

/-- Whether updating the tensor `name` of the file at `path` copied it first.
A view of the file is copied before a write; a tensor copied out of the file
is written in place. -/
private def updateCopies (path : System.FilePath) (name : String) (zeros : RawTensor) : IO Bool := do
  let tensor ← readOne path name
  let before ← Tyr.Data.valueUpdateCopies
  -- `lazyPure` runs the pure update here, between the two counter readings.
  let _ ← IO.lazyPure fun _ => RawTensor.copyInto! tensor zeros
  return (← Tyr.Data.valueUpdateCopies).count > before.count

/-- On the CPU a tensor at a 64-byte boundary is a view of the file: an update
copies it, and the file keeps its bytes. -/
@[test] def testAlignedTensorIsAView : IO Unit := IO.FS.withTempDir fun dir => do
  let path := dir / "aligned.safetensors"
  let values := (Array.range 16).map (·.toFloat + 1)
  RawTensor.saveSafeTensors path #[("f32", (Tensor.fromFloatArray values).raw)]
  LeanTest.assertTrue (← updateCopies path "f32" (Tensor.fromFloatArray (Array.replicate 16 0)).raw)
  let some stored := (← Source.open path).tensors["f32"]? | LeanTest.fail "no f32"
  let again ← RawTensor.safeTensorsLoad #[.exact stored] .CPU
  LeanTest.assertEqual (again.map (·.toFloatArray)) #[values]

/-- A tensor away from a 64-byte boundary is copied out of the file: an update
writes it in place. -/
@[test] def testUnalignedTensorIsACopy : IO Unit := IO.FS.withTempDir fun dir => do
  let path := dir / "unaligned.safetensors"
  let header := "{\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}"
  -- Padded so the data starts four bytes past a 64-byte boundary.
  let header := header.pushn ' ' ((64 + 4 - (8 + header.utf8ByteSize) % 64) % 64)
  writeRaw path header (ByteArray.mk #[0, 0, 192, 63])
  LeanTest.assertTrue (!(← updateCopies path "b" (Tensor.fromFloatArray #[0]).raw))

/-- A tensor read at another dtype equals the stored tensor converted after
the read, at a 64-byte boundary or away from one, and is not a view of the
file: an update writes it in place. -/
@[test] def testConvertedReadEqualsCastAfterRead : IO Unit := IO.FS.withTempDir fun dir => do
  let path := dir / "converted.safetensors"
  let values := (Array.range 32).map fun i => i.toFloat / 4 - 3
  RawTensor.saveSafeTensors path
    #[("a", (Tensor.fromFloatArray #[1, 2, 3]).castDType .BFloat16 |>.raw),
      ("h16", (Tensor.fromFloatArray values).castDType .BFloat16 |>.raw)]
  let src ← Source.open path
  for name in #["a", "h16"] do
    let some stored := src.tensors[name]? | LeanTest.fail s!"no {name}"
    let loaded ← RawTensor.safeTensorsLoad #[.exact stored, { stored, dtype := .Float32 }] .CPU
    let some exact := loaded[0]? | LeanTest.fail "two tensors expected"
    let some converted := loaded[1]? | LeanTest.fail "two tensors expected"
    LeanTest.assertEqual converted.dtype .Float32
    LeanTest.assertEqual converted.toFloatArray (exact.castDType! .Float32).toFloatArray
    let before ← Tyr.Data.valueUpdateCopies
    let _ ← IO.lazyPure fun _ =>
      RawTensor.copyInto! converted (Tensor.fromFloatArray (Array.replicate converted.toFloatArray.size 0)).raw
    LeanTest.assertTrue ((← Tyr.Data.valueUpdateCopies).count == before.count)
      "A converted tensor owns its storage"

/-- Overlapping ranges are rejected; a gap between ranges is accepted. -/
@[test] def testHeaderRanges : IO Unit := IO.FS.withTempDir fun dir => do
  let overlap := dir / "overlap.safetensors"
  writeRaw overlap
    "{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}"
    (ByteArray.mk #[0, 0])
  Tests.assertThrows (Source.open overlap.toString) (some "overlaps")
  let gap := dir / "gap.safetensors"
  writeRaw gap "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}" (ByteArray.mk #[0, 7])
  let src ← Source.open gap.toString
  let some a := src.tensors["a"]? | LeanTest.fail "no a"
  let loaded ← RawTensor.safeTensorsLoad #[.exact a] .CPU
  LeanTest.assertEqual (loaded.map fun t => (t.castDType! .Float32).toFloatArray) #[#[7]]

@[test] def testHeaderWithMalformedMetadataIsRejected : IO Unit := IO.FS.withTempDir fun dir => do
  let metadata := dir / "metadata.safetensors"
  writeRaw metadata "{\"__metadata__\":{\"format\":1}}" ByteArray.empty
  Tests.assertThrows (Source.open metadata.toString) (some "not a string")

/-- A directory with both layout signs is not guessed at. -/
@[test] def testDirectoryWithBothLayoutsIsRejected : IO Unit := IO.FS.withTempDir fun dir => do
  RawTensor.saveSafeTensors (dir / "model.safetensors").toString #[wEntry]
  IO.FS.writeFile (dir / "model.safetensors.index.json") "{\"weight_map\":{\"w\":\"model.safetensors\"}}"
  Tests.assertThrows (Source.open dir.toString) (some "has both")

private structure Pair where
  w : Tensor ⟨#[2, 2], .Float32, .CPU⟩
  ids : Tensor ⟨#[2], .Int64, .CPU⟩

/-- A plan's value is built from the loaded items. -/
@[test] def testPlanBuildsItsValue : IO Unit := IO.FS.withTempDir fun dir => do
  let path := (dir / "pair.safetensors").toString
  RawTensor.saveSafeTensors path #[wEntry, idsEntry]
  let plan : PlanM .CPU (Build Pair) := do
    let w ← tensor "w" ⟨#[2, 2], .Float32⟩
    let ids ← tensor "ids" ⟨#[2], .Int64⟩
    return return { w := ← w, ids := ← ids }
  let pair ← execute (← Source.open path) .CPU plan
  LeanTest.assertEqual pair.w.toFloatArray #[1, 2, 3, 4]
  LeanTest.assertEqual (Tensor.toUInt64Array pair.ids) #[7, 3]

/-- Every problem of a plan is reported at once: a missing name, a wrong
shape and a wrong dtype. -/
@[test] def testPlanReportsEveryProblem : IO Unit := IO.FS.withTempDir fun dir => do
  let path := (dir / "mixed.safetensors").toString
  RawTensor.saveSafeTensors path mixed
  let plan : PlanM .CPU (Build Unit) := do
    let _ ← tensor "absent" ⟨#[1], .Float32⟩
    let _ ← tensor "w" ⟨#[4], .Float32⟩
    let _ ← tensor "ids" ⟨#[2], .Int32⟩
    let _ ← tensor "flag" ⟨#[3], .Bool⟩
    return pure ()
  let message ← try
      let _ ← execute (← Source.open path) .CPU plan
      pure ""
    catch err => pure (toString err)
  for part in ["missing 'absent'", "'w': expected shape", "'ids': expected dtype"] do
    LeanTest.assertTrue ((message.splitOn part).length > 1) s!"{part} not in: {message}"

/-- Tensors the plan does not use are not an error. -/
@[test] def testUnusedTensorsAreSkipped : IO Unit := IO.FS.withTempDir fun dir => do
  let path := (dir / "mixed.safetensors").toString
  RawTensor.saveSafeTensors path mixed
  let plan : PlanM .CPU (Build (Tensor ⟨#[3], .Bool, .CPU⟩)) := tensor "flag" ⟨#[3], .Bool⟩
  let flag ← execute (← Source.open path) .CPU plan
  LeanTest.assertEqual (flag.castDType .Float32).toFloatArray #[1, 0, 1]

/-- `stack` makes one tensor of several stored ones along a new first axis. -/
@[test] def testStack : IO Unit := IO.FS.withTempDir fun dir => do
  let path := (dir / "parts.safetensors").toString
  RawTensor.saveSafeTensors path #[("p.0", (Tensor.fromFloatArray #[1, 2]).raw),
    ("p.1", (Tensor.fromFloatArray #[3, 4]).raw)]
  let plan : PlanM .CPU (Build (Tensor ⟨#[2, 2], .Float32, .CPU⟩)) :=
    stack #v["p.0", "p.1"] #[2] .Float32
  let stacked ← execute (← Source.open path) .CPU plan
  LeanTest.assertEqual stacked.toFloatArray #[1, 2, 3, 4]

/-- NVFP4 matrices dequantized as they are loaded are the matrices of the
bank loaded packed and dequantized afterwards. -/
@[test] def testNVFP4DenseIsTheDequantizedBank : IO Unit := IO.FS.withTempDir fun dir => do
  let path := dir / "packed.safetensors"
  let matrix (i : Nat) : Array (String × RawTensor) :=
    #[(s!"m.{i}.weight_packed",
        ((Tensor.fromFloatArray ((Array.range 16).map fun j => (17 * (i + 1) * (j + 3) % 256).toFloat)).castDType .UInt8
          |>.reshape #[2, 8]).raw),
      (s!"m.{i}.weight_scale",
        ((Tensor.fromFloatArray #[0.5 + i.toFloat, 2]).castDType .Float8E4M3FN |>.reshape #[2, 1]).raw),
      (s!"m.{i}.weight_global_scale", ((Tensor.fromFloatArray #[4 + i.toFloat]).reshape #[]).raw)]
  RawTensor.saveSafeTensors path (matrix 0 ++ matrix 1)
  let prefixes : Vector String 2 := #v["m.0", "m.1"]
  let bank ← execute (← Source.open path) .CPU (nvfp4Bank prefixes 2 16)
  let dense ← execute (← Source.open path) .CPU (nvfp4Dense prefixes 2 16 .Float32)
  let expected := (bank.dequant (by decide) .Float32).toFloatArray
  LeanTest.assertTrue (expected.any (· != 0)) "the bank dequantizes to zeros"
  LeanTest.assertEqual dense.toFloatArray expected

end Tests.SafeTensorsPlan
