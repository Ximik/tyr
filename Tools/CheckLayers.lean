import Lean

/-! `CheckLayers` fails if a module under `Tyr/` is outside `Tyr.Core`, `Tyr.IO`,
`Tyr.Lib` and `Tyr.Model`, imports a module of this package that is outside
them or in a layer to its right, or has no `.olean`; if a module under
`Tyr.Core.FFI` imports a `Tyr` module outside it; or if a module under `Tyr/`,
`Tests`, `Examples` or `Tools` outside `Tyr.Core.FFI` declares an `extern`
constant. The extern check reads each compiled module, so it runs after the
build; a module of `Tests`, `Examples` or `Tools` without an `.olean` is
reported and skipped. It also fails if `Tyr.lean` imports a `Tyr.Model` module
or does not reach, through imports, every module of `Tyr.Core`, `Tyr.IO` and
`Tyr.Lib` outside `Tyr.Core.FFI`; or if a constant declared in a module
`Tyr.<layer>.<D>…` is named outside `Tyr.<D>` (`Tyr` for `Tyr.Core`) without
being in the namespace of a type former declared in another module (a name
Lean reserves for a lemma it generates on demand, such as `f.congr_simp`, is
not checked); or if a
module under `Tyr/` outside `Tyr.Core.FFI` declares a constant whose name ends
in `!`; or if a constant of a module under `Tyr/` uses a panic primitive or a
function whose name ends in `!` (`xs[i]!`, `Option.get!`, `panic!` and the like),
except a module under `Tyr.Core` or `Tyr.IO` using an aborting raw operation
of `Tyr.Core.FFI`, and `Tyr.invariantFailure!`, which any module may use. Code that runs only while elaborating (deriving handlers,
`deriving FromJson` output) is exempt. -/

open Lean

private def layers : Array String := #["Core", "IO", "Lib", "Model"]

/-- Each module root of this package and its directory, as `lakefile.lean`'s
`srcDir`s place them. -/
private def sourceRoots : Array (String × System.FilePath) :=
  #[("Tyr", "Tyr"), ("Tests", "tests/Tests"), ("Examples", "Examples"), ("Tools", "Tools")]

/-- The position of `module`'s layer in `layers`; `none` outside `Tyr.<layer>`. -/
private def layerOf? (module : Name) : Option Nat :=
  match module.components with
  | `Tyr :: layer :: _ => layers.findIdx? (· == layer.toString)
  | _ => none

private def inFFI (module : Name) : Bool := (`Tyr.Core.FFI).isPrefixOf module

private def inPackage (module : Name) : Bool :=
  match module.components with
  | root :: _ => sourceRoots.any (·.1 == root.toString)
  | [] => false

/-- The imports of `module`, in layer `layer`, that come from this package and
are outside the layers, in a later layer, or outside `Tyr.Core.FFI` when
`module` is in it. -/
def violations (module : Name) (layer : Nat) (imports : Array Name) : Array Name :=
  imports.filter fun imported =>
    match layerOf? imported with
    | some importedLayer => importedLayer > layer || (inFFI module && !inFFI imported)
    | none => inPackage imported

private def modelLayer : Nat := layers.size - 1

/-- The modules reachable from `root` through `imports`, `root` included. -/
partial def reachable (imports : NameMap (Array Name)) (root : Name) : NameSet :=
  let rec visit (seen : NameSet) (module : Name) : NameSet :=
    if seen.contains module then seen
    else ((imports.find? module).getD #[]).foldl visit (seen.insert module)
  visit {} root

/-- The module of `path`, a file under `dir`, the directory of module root `root`. -/
private def moduleName (root : String) (dir path : System.FilePath) : Name :=
  let relative := ((path.withExtension "").toString.drop (dir.toString.length + 1)).toString
  (System.FilePath.mk relative).components.foldl Name.mkStr (Name.mkSimple root)

/-- The number of `extern` attribute entries the compiled `module` exports. -/
def externCount (module : Name) : IO Nat := do
  let (data, region) ← readModuleData (← findOLean module)
  let count := (data.entries.find? (·.1 == externAttr.ext.name)).map (·.2.size) |>.getD 0
  unsafe region.free
  return count

/-- The namespace that constants of `module` must be in: `Tyr` for `Tyr.Core`,
`Tyr.<D>` for `Tyr.<layer>.<D>…`. -/
private def namespaceOf? (module : Name) : Option Name :=
  match module.components with
  | `Tyr :: `Core :: _ => some `Tyr
  | `Tyr :: _ :: d :: _ => some (Name.mkStr `Tyr d.toString)
  | _ => none

/-- Whether a proper prefix of `name` is a type former of `env` (a constant whose
type ends in a sort) declared outside the module with index `moduleIdx`. -/
private def inForeignType (env : Environment) (moduleIdx : ModuleIdx) (name : Name) : Bool :=
  let rec go : Name → Bool
    | .anonymous => false
    | p@(.str q _) | p@(.num q _) =>
        (match env.find? p with
         | some info => info.type.getForallBody.isSort && env.getModuleIdxFor? p != some moduleIdx
         | none => false) || go q
  go name.getPrefix

/-- Constants of the `Tyr` modules in `modules` named against `namespaceOf?`, with their module. -/
def misnamed (env : Environment) (modules : Array Name) : Array (Name × Name) := Id.run do
  let mut out := #[]
  for (name, _) in env.constants.map₁.toList do
    let userName := (privateToUserName? name).getD name
    if userName.isInternalDetail then continue
    -- Lean adds a reserved name (`f.congr_simp`, `f.eq_1`) to the module that first asks for it.
    if isReservedName env name then continue
    let some idx := env.getModuleIdxFor? name | continue
    let module := env.header.moduleNames[idx.toNat]!
    if !modules.contains module then continue
    let some ns := namespaceOf? module | continue
    if ns.isPrefixOf userName || inForeignType env idx userName then continue
    out := out.push (userName, module)
  return out.qsort (fun a b => a.1.toString < b.1.toString)

/-- Constants of the modules in `modules` outside `Tyr.Core.FFI` whose name ends in `!`, with their module. -/
def bangOutsideFFI (env : Environment) (modules : Array Name) : Array (Name × Name) := Id.run do
  let mut out := #[]
  for (name, _) in env.constants.map₁.toList do
    let userName := (privateToUserName? name).getD name
    if userName.isInternalDetail then continue
    let .str _ last := userName | continue
    if !last.endsWith "!" then continue
    let some idx := env.getModuleIdxFor? name | continue
    let module := env.header.moduleNames[idx.toNat]!
    if !modules.contains module || inFFI module then continue
    out := out.push (userName, module)
  return out.qsort (fun a b => a.1.toString < b.1.toString)

/-- The functions `panic!` expands to. -/
private def panicPrimitives : NameSet := NameSet.empty.insertMany #[
  ``panic, ``panicCore, ``panicWithPos, ``panicWithPosWithDecl]

/-- Whether a constant of `module` may not use `name`: a panic primitive, or a
function named `…!`, the suffix of a function that panics or aborts when its
precondition fails. A typed operation of `Tyr.Core` or `Tyr.IO` may use an
aborting raw operation of `Tyr.Core.FFI`: it passes only what its own type
establishes. `Tyr.invariantFailure!` aborts and never returns a value. -/
private def forbidden (env : Environment) (module name : Name) : Bool :=
  panicPrimitives.contains name ||
    name != `Tyr.invariantFailure! && match name with
    | .str _ last => last.endsWith "!" &&
        !(((`Tyr.Core).isPrefixOf module || (`Tyr.IO).isPrefixOf module) &&
          (env.getModuleIdxFor? name).any fun idx => inFFI env.header.moduleNames[idx.toNat]!)
    | _ => false

private def elaborationMonads : NameSet := NameSet.empty.insertMany #[
  ``Lean.Elab.Command.CommandElabM, ``Lean.Elab.Term.TermElabM, ``Lean.Meta.MetaM, ``Lean.CoreM, ``Lean.MacroM]

/-- Whether `type` runs only while elaborating: it names one of Lean's
elaboration monads, directly or through abbreviations. -/
private partial def elaborationOnly (env : Environment) (type : Expr) : Bool :=
  type.getUsedConstants.any fun name =>
    elaborationMonads.contains name ||
      (getReducibilityStatusCore env name == .reducible &&
        (env.find? name).any fun info => (info.value?).any (elaborationOnly env))

/-- The declaration that `name` belongs to: `name` without the components Lean
adds for auxiliary definitions, matches and proofs. -/
private partial def ownerOf (name : Name) : Name :=
  match name with
  | .str p s =>
    if s.startsWith "_" || s.startsWith "match_" || s.startsWith "proof_" || s.startsWith "eq_" ||
        s == "go" || s == "loop" then ownerOf p
    else name
  | .num p _ => ownerOf p
  | .anonymous => name

/-- Lean's `deriving FromJson`/`ToJson` handlers emit their own `xs[i]!`, in a
function `fromJson`/`toJson` under the instance; a hand-written instance holds
its code in the instance itself. -/
private def derivedJson (name : Name) : Bool :=
  match name.eraseMacroScopes with
  | .str (.str _ inst) fn =>
    (fn == "fromJson" && inst.startsWith "instFromJson") || (fn == "toJson" && inst.startsWith "instToJson")
  | _ => false

/-- Constants of the modules in `modules` that use a function `forbidden` to them, with their
module and those functions. -/
def panickingUses (env : Environment) (modules : Array Name) : Array (Name × Name × Array Name) := Id.run do
  let mut out := #[]
  for (name, info) in env.constants.map₁.toList do
    let some idx := env.getModuleIdxFor? name | continue
    let module := env.header.moduleNames[idx.toNat]!
    if !modules.contains module then continue
    let some value := info.value? (allowOpaque := true) | continue
    let used := value.getUsedConstants.filter (forbidden env module)
    if used.isEmpty then continue
    let owner := ownerOf name.eraseMacroScopes
    if derivedJson owner then continue
    if (env.find? owner).any (elaborationOnly env ·.type) then continue
    out := out.push ((privateToUserName? name).getD name, module, used)
  return out.qsort (fun a b => a.1.toString < b.1.toString)

private def parseImports (path : System.FilePath) : IO (Option (Array Name)) := do
  let (imports, _, messages) ← Elab.parseImports (← IO.FS.readFile path) path.toString
  return if messages.hasErrors then none else some (imports.map (·.module))

def main : IO UInt32 := do
  let mut failed := false
  let mut built : Array Name := #[]
  let mut importsOf : NameMap (Array Name) := {}
  initSearchPath (← findSysroot)
  match ← parseImports "Tyr.lean" with
  | none =>
      IO.eprintln "Tyr.lean: cannot parse imports"
      failed := true
  | some imports =>
      importsOf := importsOf.insert `Tyr imports
      for imported in violations `Tyr (modelLayer - 1) imports do
        IO.eprintln s!"Tyr imports {imported}"
        failed := true
  for (root, dir) in sourceRoots do
    let files ← System.FilePath.walkDir dir
    for path in files.qsort (·.toString < ·.toString) do
      if path.extension != some "lean" then continue
      let module := moduleName root dir path
      if ← (← findOLean module).pathExists then built := built.push module
      else if root == "Tyr" then
        IO.eprintln s!"{module}: not built"
        failed := true
      else IO.eprintln s!"{module}: not built, extern check skipped"
      if root != "Tyr" then continue
      let some layer := layerOf? module
        | IO.eprintln s!"{module} is outside Tyr.Core, Tyr.IO, Tyr.Lib and Tyr.Model"
          failed := true
          continue
      let some imports ← parseImports path
        | IO.eprintln s!"{path}: cannot parse imports"
          failed := true
          continue
      importsOf := importsOf.insert module imports
      for imported in violations module layer imports do
        IO.eprintln s!"{module} imports {imported}"
        failed := true
  let fromTyr := reachable importsOf `Tyr
  for module in (importsOf.toArray.map (·.1)).qsort (·.toString < ·.toString) do
    if (layerOf? module).any (· < modelLayer) && !inFFI module && !fromTyr.contains module then
      IO.eprintln s!"{module} is not imported from Tyr"
      failed := true
  let tyrModules := built.filter (layerOf? · |>.isSome)
  let env ← importModules ((tyrModules.push `Lean).map ({ module := · })) {}
  for (name, module) in misnamed env tyrModules do
    IO.eprintln s!"{module} declares {name} outside {(namespaceOf? module).getD .anonymous}"
    failed := true
  for (name, module) in bangOutsideFFI env tyrModules do
    IO.eprintln s!"{module} declares {name} outside Tyr.Core.FFI"
    failed := true
  for (name, module, used) in panickingUses env tyrModules do
    IO.eprintln s!"{module}: {name} uses {used.toList}"
    failed := true
  for module in built do
    if inFFI module then continue
    let count ← externCount module
    if count > 0 then
      IO.eprintln s!"{module} declares {count} extern constants outside Tyr.Core.FFI"
      failed := true
  return if failed then 1 else 0
