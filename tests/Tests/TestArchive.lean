import LeanTest
import Tyr.IO.Archive

/-! Archive extraction: the entries that land, and the entries that must not. -/

namespace Tests.TestArchive

open Tyr

/-- Archives written by Python's `tarfile` (pax format) and `zipfile`
(deflate). Keeping them here makes the test independent of a Python
installation. `goodTarGz` holds a directory `top`, `top/a.txt`,
`top/sub/run.sh` and a file whose name is longer than the ustar name field;
`goodZip` holds `top/a.txt` and `top/sub/b.txt`. -/
private def goodTarGz : ByteArray := ByteArray.mk #[
  31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 237, 214, 193, 10, 131, 32, 28, 199, 113, 207, 123, 138,
  198, 238, 154, 166, 121, 26, 236, 184, 227, 94, 193, 40, 230, 32, 90, 164, 65, 143, 63, 219,
  97, 80, 52, 118, 178, 96, 253, 62, 23, 59, 8, 29, 254, 124, 85, 255, 108, 25, 137, 44, 13, 114,
  41, 223, 107, 48, 95, 23, 190, 115, 21, 182, 39, 138, 172, 160, 119, 222, 116, 225, 151, 100,
  159, 124, 152, 191, 161, 126, 240, 155, 206, 63, 159, 205, 95, 43, 17, 230, 159, 98, 254, 209,
  153, 186, 181, 230, 64, 96, 199, 253, 187, 190, 96, 93, 223, 80, 103, 227, 245, 175, 149, 250,
  222, 63, 23, 211, 254, 121, 42, 53, 250, 95, 197, 233, 200, 138, 71, 195, 156, 197, 25, 176,
  75, 148, 81, 118, 185, 153, 225, 90, 153, 178, 234, 226, 245, 191, 208, 253, 167, 121, 193,
  245, 188, 127, 193, 21, 73, 6, 244, 31, 29, 151, 89, 210, 26, 111, 207, 227, 69, 80, 110, 132,
  213, 207, 230, 62, 62, 66, 113, 8, 109, 113, 255, 199, 30, 239, 239, 247, 191, 154, 246, 159,
  241, 76, 226, 254, 95, 197, 88, 30, 170, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 248, 47, 47, 0, 77,
  228, 130, 0, 40, 0, 0]

private def escapeTarGz : ByteArray := ByteArray.mk #[
  31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 237, 205, 49, 10, 2, 65, 16, 4, 192, 121, 138, 47, 216, 219,
  131, 101, 255, 115, 129, 129, 32, 40, 222, 42, 247, 124, 71, 35, 49, 22, 65, 172, 162, 161,
  135, 73, 122, 156, 206, 83, 41, 143, 236, 111, 135, 99, 25, 219, 136, 143, 171, 169, 183, 246,
  236, 244, 222, 105, 126, 185, 243, 63, 215, 222, 91, 236, 106, 124, 193, 117, 29, 203, 37, 231,
  227, 63, 109, 1, 0, 0, 0, 0, 0, 0, 0, 0, 192, 47, 186, 3, 81, 16, 138, 43, 0, 40, 0, 0]

private def linkTarGz : ByteArray := ByteArray.mk #[
  31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 237, 205, 59, 10, 128, 48, 0, 68, 193, 28, 197, 27, 40, 18,
  204, 121, 44, 69, 81, 241, 3, 30, 223, 96, 41, 182, 41, 132, 153, 230, 109, 183, 199, 178, 214,
  211, 48, 143, 161, 160, 38, 235, 98, 124, 154, 189, 251, 177, 83, 215, 164, 80, 181, 87, 40,
  239, 220, 143, 126, 203, 151, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 254, 227, 6, 170, 12, 98, 224, 0,
  40, 0, 0]

private def goodZip : ByteArray := ByteArray.mk #[
  80, 75, 3, 4, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 236, 110, 96, 159, 8, 0, 0, 0, 6, 0, 0, 0, 9, 0,
  0, 0, 116, 111, 112, 47, 97, 46, 116, 120, 116, 75, 204, 41, 200, 72, 228, 2, 0, 80, 75, 3, 4,
  20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 117, 167, 227, 230, 7, 0, 0, 0, 5, 0, 0, 0, 13, 0, 0, 0, 116,
  111, 112, 47, 115, 117, 98, 47, 98, 46, 116, 120, 116, 75, 74, 45, 73, 228, 2, 0, 80, 75, 1, 2,
  20, 3, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 236, 110, 96, 159, 8, 0, 0, 0, 6, 0, 0, 0, 9, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 128, 1, 0, 0, 0, 0, 116, 111, 112, 47, 97, 46, 116, 120, 116, 80, 75,
  1, 2, 20, 3, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 117, 167, 227, 230, 7, 0, 0, 0, 5, 0, 0, 0, 13, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 1, 47, 0, 0, 0, 116, 111, 112, 47, 115, 117, 98, 47, 98, 46,
  116, 120, 116, 80, 75, 5, 6, 0, 0, 0, 0, 2, 0, 2, 0, 114, 0, 0, 0, 97, 0, 0, 0, 0, 0]

private def escapeZip : ByteArray := ByteArray.mk #[
  80, 75, 3, 4, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 131, 22, 220, 140, 3, 0, 0, 0, 1, 0, 0, 0, 11, 0,
  0, 0, 46, 46, 47, 101, 118, 105, 108, 46, 116, 120, 116, 171, 0, 0, 80, 75, 1, 2, 20, 3, 20, 0,
  0, 0, 8, 0, 0, 0, 33, 0, 131, 22, 220, 140, 3, 0, 0, 0, 1, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 128, 1, 0, 0, 0, 0, 46, 46, 47, 101, 118, 105, 108, 46, 116, 120, 116, 80, 75, 5, 6,
  0, 0, 0, 0, 1, 0, 1, 0, 57, 0, 0, 0, 44, 0, 0, 0, 0, 0]

/-- A zip archive holding `a.txt` and `d/b.txt`. -/
private def flatZip : ByteArray := ByteArray.mk #[
  80, 75, 3, 4, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 236, 110, 96, 159, 8, 0, 0, 0, 6, 0, 0, 0, 5, 0,
  0, 0, 97, 46, 116, 120, 116, 75, 204, 41, 200, 72, 228, 2, 0, 80, 75, 3, 4, 20, 0, 0, 0, 8, 0, 0, 0, 33,
  0, 117, 167, 227, 230, 7, 0, 0, 0, 5, 0, 0, 0, 7, 0, 0, 0, 100, 47, 98, 46, 116, 120, 116, 75, 74, 45, 73,
  228, 2, 0, 80, 75, 1, 2, 20, 3, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 236, 110, 96, 159, 8, 0, 0, 0, 6,
  0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 1, 0, 0, 0, 0, 97, 46, 116, 120, 116, 80, 75,
  1, 2, 20, 3, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 117, 167, 227, 230, 7, 0, 0, 0, 5, 0, 0, 0, 7, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 1, 43, 0, 0, 0, 100, 47, 98, 46, 116, 120, 116, 80, 75, 5, 6, 0,
  0, 0, 0, 2, 0, 2, 0, 104, 0, 0, 0, 87, 0, 0, 0, 0, 0]

private def expectFailure (action : IO Unit) : IO Unit := do
  let failed ← try action; pure false catch _ => pure true
  LeanTest.assertTrue failed

private def write (dir : System.FilePath) (name : String) (bytes : ByteArray) : IO System.FilePath := do
  let path := dir / name
  IO.FS.writeBinFile path bytes
  pure path

@[test]
def testTarGzExtractsEveryEntryWithoutTheTopDirectory : IO Unit := IO.FS.withTempDir fun dir => do
  let archive ← write dir "good.tar.gz" goodTarGz
  let dest := dir / "out"
  Archive.extract #[archive] dest (lift := true)
  LeanTest.assertEqual (← IO.FS.readFile (dest / "a.txt")) "alpha\n"
  LeanTest.assertEqual (← IO.FS.readFile (dest / "sub" / "run.sh")) "#!/bin/sh\n"
  LeanTest.assertEqual (← IO.FS.readFile (dest / String.ofList (List.replicate 120 'd') / "long.txt")) "long\n"
  LeanTest.assertTrue (!(← (dir / "out.partial").pathExists))

@[test]
def testZipExtractsEveryEntry : IO Unit := IO.FS.withTempDir fun dir => do
  let archive ← write dir "good.zip" goodZip
  let dest := dir / "out"
  Archive.extract #[archive] dest
  LeanTest.assertEqual (← IO.FS.readFile (dest / "top" / "a.txt")) "alpha\n"
  LeanTest.assertEqual (← IO.FS.readFile (dest / "top" / "sub" / "b.txt")) "beta\n"

/-- Only a single top-level directory is lifted: an archive with a file beside
its directory keeps its layout. -/
@[test]
def testSeveralTopLevelEntriesAreKept : IO Unit := IO.FS.withTempDir fun dir => do
  let archive ← write dir "flat.zip" flatZip
  let dest := dir / "out"
  Archive.extract #[archive] dest (lift := true)
  LeanTest.assertEqual (← IO.FS.readFile (dest / "a.txt")) "alpha\n"
  LeanTest.assertEqual (← IO.FS.readFile (dest / "d" / "b.txt")) "beta\n"
  LeanTest.assertTrue (!(← (dir / "out.partial").pathExists))

/-- A zip entry whose data does not match the CRC-32 of the zip directory fails
the extraction. -/
@[test]
def testZipCrcMismatchFails : IO Unit := IO.FS.withTempDir fun dir => do
  -- Byte 103 is the first byte of `a.txt`'s CRC-32 in the central directory.
  let archive ← write dir "crc.zip" (flatZip.set! 103 237)
  expectFailure (Archive.extract #[archive] (dir / "out"))
  LeanTest.assertTrue (!(← (dir / "out").pathExists))

/-- An entry that names a path outside the destination, or a link, fails the
extraction, and the destination does not appear. -/
@[test]
def testUnsafeEntriesFail : IO Unit := IO.FS.withTempDir fun dir => do
  for (name, bytes) in [("escape.tar.gz", escapeTarGz), ("link.tar.gz", linkTarGz),
      ("escape.zip", escapeZip)] do
    let archive ← write dir name bytes
    let dest := dir / (name ++ ".out")
    expectFailure (Archive.extract #[archive] dest)
    LeanTest.assertTrue (!(← dest.pathExists))
  LeanTest.assertTrue (!(← (dir / "evil.txt").pathExists))
  LeanTest.assertTrue (!(← (dir.parent.getD dir / "evil.txt").pathExists))

/-- Data that is neither gzip nor zip is not extracted. -/
@[test]
def testUnknownFormatFails : IO Unit := IO.FS.withTempDir fun dir => do
  let archive ← write dir "plain.bin" "not an archive".toUTF8
  expectFailure (Archive.extract #[archive] (dir / "out"))
  LeanTest.assertTrue (!(← (dir / "out").pathExists))

/-- A truncated archive fails instead of extracting what was read. -/
@[test]
def testTruncatedTarGzFails : IO Unit := IO.FS.withTempDir fun dir => do
  let archive ← write dir "cut.tar.gz" (goodTarGz.extract 0 (goodTarGz.size - 12))
  expectFailure (Archive.extract #[archive] (dir / "out"))
  LeanTest.assertTrue (!(← (dir / "out").pathExists))

end Tests.TestArchive
