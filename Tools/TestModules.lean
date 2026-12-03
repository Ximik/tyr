import Lean
import LeanTest

/-!
Print, as one JSON object keyed by module name, each module `<Root>` (the file
`<dir>.lean`) and `<Root>.*` (the files under `<dir>`): whether it has an
`.olean`, and if so its imports and its number of LeanTest tests (`@[test]`,
`@[test_ignore]` and `@[test_should_error]` declarations), read from the
compiled module.

Usage: `TestModules <dir> <Root>`
-/

open Lean

/-- A tag attribute's entries are stored under the name of the declaration that
registers it. -/
def testAttributes : Array Name :=
  #[``LeanTest.testAttr, ``LeanTest.testIgnoreAttr, ``LeanTest.testShouldErrorAttr]

def describe (module : Name) : IO Json := do
  let olean ← findOLean module
  unless ← olean.pathExists do return Json.mkObj [("built", false)]
  -- The region is never freed: compiled code may evaluate pure reads of `data`
  -- after an `IO` action that frees it.
  let (data, _) ← readModuleData olean
  let imports := data.imports.map (toString ·.module)
  let tests : Nat := data.entries.foldl (init := 0) fun count (ext, entries) =>
    if testAttributes.contains ext then count + entries.size else count
  return Json.mkObj [("built", true), ("imports", toJson imports), ("tests", tests)]

def main : List String → IO UInt32
  | [dir, root] => do
    initSearchPath (← findSysroot)
    let mut modules : Array Name := #[]
    if ← System.FilePath.pathExists (dir ++ ".lean") then modules := modules.push (Name.mkSimple root)
    for path in ← System.FilePath.walkDir dir do
      if path.extension != some "lean" then continue
      let relative := ((path.withExtension "").toString.drop (dir.length + 1)).toString
      modules := modules.push <|
        (System.FilePath.mk relative).components.foldl Name.mkStr (Name.mkSimple root)
    let described ← modules.mapM fun module => return (toString module, ← describe module)
    IO.println (Json.mkObj described.toList).compress
    return 0
  | _ => do
    IO.eprintln "Usage: TestModules <dir> <Root>"
    return 1
