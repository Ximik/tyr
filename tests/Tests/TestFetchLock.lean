import LeanTest
import Tyr.IO.Fetch

/-! Lock files: the entries a lock parses to, and the locks that are refused. -/

namespace Tests.FetchLock

open Tyr.Fetch

private def sha (c : Char) : String := String.ofList (List.replicate 64 c)
private def commit : String := String.ofList (List.replicate 40 'a')

private def lockOf (entry : String) : String := "{\"entries\": {\"k\": " ++ entry ++ "}}"

private def refuses (entry : String) (part : String) : IO Unit :=
  match Lock.parse (lockOf entry) with
  | .ok _ => LeanTest.fail s!"accepted: {entry}"
  | .error err => LeanTest.assertTrue ((err.splitOn part).length > 1) s!"'{part}' not in: {err}"

@[test] def testHubEntry : IO Unit := do
  let text := lockOf <| "{\"source\": {\"huggingface\": \"org/model\", \"revision\": \"" ++ commit ++
    "\"}, \"files\": {\"b.bin\": \"" ++ sha 'b' ++ "\", \"a/x.json\": \"" ++ sha 'a' ++ "\"}}"
  let entry ← IO.ofExcept ((← IO.ofExcept (Lock.parse text)).entry "k")
  let files ← IO.ofExcept (#[("a/x.json", sha 'a'), ("b.bin", sha 'b')].mapM fun (name, hash) => File.of? name hash)
  LeanTest.assertTrue (entry == { origin := .huggingface "org/model" commit files })
  LeanTest.assertEqual (entry.files.map (·.name)) #["a/x.json", "b.bin"]

@[test] def testUrlEntry : IO Unit := do
  let text := lockOf <| "{\"source\": {\"url\": \"https://example.org/x.zip\"}, \"files\": {\"x.zip\": \"" ++
    sha 'c' ++ "\"}, \"unpack\": true}"
  let entry ← IO.ofExcept ((← IO.ofExcept (Lock.parse text)).entry "k")
  let file ← IO.ofExcept (File.of? "x.zip" (sha 'c'))
  LeanTest.assertTrue (entry == { origin := .url "https://example.org/x.zip" file, unpack := true })

@[test] def testMissingKey : IO Unit := do
  let lock ← IO.ofExcept (Lock.parse "{\"entries\": {}}")
  LeanTest.assertTrue (lock.entry "k" matches .error _)

@[test] def testRefusedLocks : IO Unit := do
  let hub := "\"source\": {\"huggingface\": \"org/model\", \"revision\": \"" ++ commit ++ "\"}"
  let file (name : String) := "\"" ++ name ++ "\": \"" ++ sha 'a' ++ "\""
  refuses ("{\"source\": {\"url\": \"https://example.org/x\"}, \"files\": {" ++ file "a" ++ ", " ++ file "b" ++ "}}")
    "exactly one file"
  refuses ("{" ++ hub ++ ", \"files\": {}}") "no files"
  refuses ("{" ++ hub ++ ", \"files\": {\"a\": \"" ++ (sha 'a').toUpper ++ "\"}}") "not a lowercase SHA-256"
  refuses ("{" ++ hub ++ ", \"files\": {" ++ file "../a" ++ "}}") "unsafe file name"
  refuses ("{" ++ hub ++ ", \"files\": {" ++ file "/a" ++ "}}") "unsafe file name"
  refuses ("{" ++ hub ++ ", \"files\": {" ++ file ".verified/a" ++ "}}") "unsafe file name"
  refuses ("{\"source\": {\"huggingface\": \"org/model\", \"revision\": \"main\"}, \"files\": {" ++ file "a" ++ "}}")
    "not a commit hash"
  refuses ("{\"source\": {\"huggingface\": \"org/model\", \"revision\": \"" ++ commit ++
    "\", \"url\": \"https://example.org/x\"}, \"files\": {" ++ file "a" ++ "}}") "exactly one of"
  refuses ("{\"files\": {" ++ file "a" ++ "}}") "no source"
  refuses ("{" ++ hub ++ ", \"files\": {" ++ file "a" ++ "}, \"unpack\": 1}") "expected a boolean"

end Tests.FetchLock
