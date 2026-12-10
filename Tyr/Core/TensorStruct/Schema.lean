import Lean
import Tyr.Core.TensorStruct

/-!
# Tyr.Core.TensorStruct.Schema

Schema-oriented structural metadata for `TensorStruct` values.

It describes the leaves of a value (`ToTensorStructSchema`), lists and replaces
them through the path-aware traversal of `TensorStruct` (`TensorStruct.leaves`,
`TensorStruct.replaceLeaves`), and builds a value from its type alone
(`TensorStructBuild`).
-/

namespace Tyr

open Lean

private def renderPath (path : TensorLeafPath) : String :=
  let rendered := toString path
  if rendered.isEmpty then "<root>" else rendered

private def shapeToString (s : Shape) : String :=
  "[" ++ String.intercalate ", " (s.toList.map toString) ++ "]"

private def shapeToNatArray (s : Shape) : Array Nat :=
  s

/-- One structural leaf in a `TensorStruct` schema. -/
structure TensorLeafSpec where
  path : TensorLeafPath := {}
  role : TensorLeafRole := .diff
  shape : Option (Array Nat) := none
  dtype : Option String := none
  deriving Repr, BEq, DecidableEq

/-- Structural schema for a `TensorStruct` value. -/
structure TensorStructSchema where
  typeName : Name := Name.anonymous
  leaves : Array TensorLeafSpec := #[]
  deriving Repr

namespace TensorStructSchema

def leafPaths (schema : TensorStructSchema) : Array TensorLeafPath :=
  schema.leaves.map (·.path)

def renderedLeafPaths (schema : TensorStructSchema) : Array String :=
  schema.leafPaths.map (fun path => toString path)

/-- Render a human-readable summary of the model structure. -/
def summary (schema : TensorStructSchema) : String :=
  let header := s!"Model Structure: {schema.typeName}\n"
  let line := "--------------------------------------------------\n"
  let leaves := schema.leaves.foldl (init := "") fun acc leaf =>
    let shapeStr := match leaf.shape with
      | some s => s!"{s}"
      | none => "static"
    acc ++ s!"{renderPath leaf.path} : {shapeStr} ({reprStr leaf.role})\n"
  header ++ line ++ leaves ++ line

end TensorStructSchema

/--
Controls which tensor leaves participate in flatten/rebuild operations.

- `.diffOnly` keeps only differentiable leaves.
- `.diffAndFrozen` keeps differentiable and frozen tensor leaves.
-/
inductive TensorLeafSelection where
  | diffOnly
  | diffAndFrozen
  deriving Repr, BEq, DecidableEq

namespace TensorLeafSelection

def includesRole : TensorLeafSelection → TensorLeafRole → Bool
  | .diffOnly, .diff => true
  | .diffOnly, _ => false
  | .diffAndFrozen, .diff => true
  | .diffAndFrozen, .frozen => true
  | .diffAndFrozen, .static => false

end TensorLeafSelection

/-- Runtime tensor payload for one flattened structured leaf. -/
structure TensorLeafValue where
  role : TensorLeafRole := .diff
  path : TensorLeafPath := {}
  payload : Sigma Tensor

instance : Repr TensorLeafValue where
  reprPrec leaf _ := s!"TensorLeafValue({reprStr leaf.role}, {reprStr leaf.payload.1})"

namespace TensorLeafValue

def ofTensor {σ : StaticSpec} (role : TensorLeafRole) (t : Tensor σ) (path : TensorLeafPath := {}) :
    TensorLeafValue :=
  { role := role, path := path, payload := ⟨σ, t⟩ }

def typedShape (leaf : TensorLeafValue) : Shape :=
  leaf.payload.1.shape

def shape (leaf : TensorLeafValue) : Array Nat :=
  shapeToNatArray leaf.typedShape

def dtype (leaf : TensorLeafValue) : DType :=
  leaf.payload.2.dtype

end TensorLeafValue

/--
Schema-oriented structural view of a value. Unlike `TensorStruct`, this is
allowed to depend on the runtime shape-of-structure for containers such as
`Array`, `List`, and `Option`.
-/
class ToTensorStructSchema (α : Type) where
  typeName : Name := Name.anonymous
  describeLeaves : α → TensorLeafPath → Array TensorLeafSpec

namespace ToTensorStructSchema

def schema [ToTensorStructSchema α] (x : α) : TensorStructSchema :=
  { typeName := ToTensorStructSchema.typeName (α := α)
    leaves := ToTensorStructSchema.describeLeaves x {} }

/-- Render a human-readable summary of a value's structure. -/
def summary [ToTensorStructSchema α] (x : α) : String :=
  (schema x).summary

end ToTensorStructSchema

/--
Construction of a value whose structure its type determines: `leaf` supplies
the tensor of each leaf from its role and path, in the order
`TensorStruct.leaves` lists them.
-/
class TensorStructBuild (α : Type) where
  buildAt {m : Type → Type} [Monad m] :
    (leaf : {σ : StaticSpec} → TensorLeafRole → TensorLeafPath → m (Tensor σ)) → TensorLeafPath → m α

namespace TensorStructBuild

def build {m : Type → Type} [Monad m] [TensorStructBuild α]
    (leaf : {σ : StaticSpec} → TensorLeafRole → TensorLeafPath → m (Tensor σ)) : m α :=
  TensorStructBuild.buildAt leaf {}

end TensorStructBuild

instance {σ : StaticSpec} : TensorStructBuild (Tensor σ) where
  buildAt leaf path := leaf .diff path

instance {σ : StaticSpec} : TensorStructBuild (Frozen σ) where
  buildAt leaf path := return { tensor := ← leaf .frozen path }

instance : TensorStructBuild Unit where
  buildAt _ _ := pure ()

private def takeLeaf
    (path : TensorLeafPath)
    (leaves : Array TensorLeafValue) :
    StateT Nat (Except String) TensorLeafValue := do
  let idx ← get
  match leaves[idx]? with
  | some leaf =>
      set (idx + 1)
      pure leaf
  | none =>
      throw <| s!"Missing tensor leaf for {renderPath path}: " ++
        s!"needed leaf #{idx}, but only {leaves.size} were provided."

private def expectLeaf
    {σ : StaticSpec}
    (expectedRole : TensorLeafRole)
    (path : TensorLeafPath)
    (leaf : TensorLeafValue) :
    Except String (Tensor σ) := do
  if leaf.role != expectedRole then
    throw <| s!"Tensor leaf role mismatch at {renderPath path}: " ++
      s!"expected {reprStr expectedRole}, got {reprStr leaf.role}."
  let ⟨leafSpec, leafTensor⟩ := leaf.payload
  if leafSpec.shape != σ.shape then
    throw <| s!"Tensor leaf shape mismatch at {renderPath path}: " ++
      s!"expected {shapeToString σ.shape}, got {shapeToString leafSpec.shape}."
  if leafSpec.dtype != σ.dtype then
    throw s!"Tensor leaf dtype mismatch at {renderPath path}: expected {σ.dtype}, got {leafSpec.dtype}."
  if leafSpec.device != σ.device then
    throw s!"Tensor leaf device mismatch at {renderPath path}."
  pure (Tensor.ofRaw! leafTensor.raw)

namespace TensorStruct

/-- The tensor leaves of `x` that `selection` keeps, in traversal order, each
with its role and path. -/
def leaves [TensorStruct α] (x : α) (selection : TensorLeafSelection := .diffAndFrozen) :
    Array TensorLeafValue :=
  TensorStruct.foldAt (fun role path tensor acc =>
    if selection.includesRole role then acc.push (TensorLeafValue.ofTensor role tensor path) else acc)
    .diff {} #[] x

/-- `template` with the leaves that `selection` keeps replaced by `leaves`, in
traversal order. Fails unless `leaves` are exactly those leaves in number, and
each has the role, shape, dtype and device of the leaf it replaces. -/
def replaceLeaves [TensorStruct α] (template : α) (leaves : Array TensorLeafValue)
    (selection : TensorLeafSelection := .diffAndFrozen) : Except String α := do
  let (rebuilt, next) ← (TensorStruct.mapAtM (m := StateT Nat (Except String))
    (fun {σ} role path (tensor : Tensor σ) => do
      if selection.includesRole role then
        let leaf ← takeLeaf path leaves
        match expectLeaf (σ := σ) role path leaf with
        | .ok replaced => pure replaced
        | .error message => throw message
      else
        pure tensor)
    .diff {} template).run 0
  if next = leaves.size then
    pure rebuilt
  else
    throw <| s!"Unexpected extra tensor leaves after rebuilding {renderPath {}}: " ++
      s!"consumed {next} leaves but received {leaves.size}."

end TensorStruct

instance {σ : StaticSpec} : ToTensorStructSchema (Tensor σ) where
  describeLeaves _ path := #[{
    path, role := .diff, shape := some (shapeToNatArray σ.shape), dtype := some σ.dtype.canonicalName
  }]

instance {dtype : DType} {device : Device} : ToTensorStructSchema (ShapePackedTensor dtype device) where
  describeLeaves tensor path := ToTensorStructSchema.describeLeaves tensor.2 path

private def describeListLeaves
    [ToTensorStructSchema α]
    (xs : List α)
    (path : TensorLeafPath)
    (idx : Nat := 0) :
    Array TensorLeafSpec :=
  match xs with
  | [] => #[]
  | x :: rest =>
    ToTensorStructSchema.describeLeaves x (path.pushIndex idx) ++
      describeListLeaves rest path (idx + 1)

instance {σ : StaticSpec} : ToTensorStructSchema (Frozen σ) where
  typeName := Name.anonymous
  describeLeaves _ path := #[{
    path := path
    role := .frozen
    shape := some (shapeToNatArray σ.shape)
    dtype := some σ.dtype.canonicalName
  }]

instance {α : Type} : ToTensorStructSchema (Static α) where
  typeName := Name.anonymous
  describeLeaves _ path := #[{
    path := path
    role := .static
    shape := none
  }]

instance [ToTensorStructSchema α] [ToTensorStructSchema β] : ToTensorStructSchema (α × β) where
  typeName := Name.anonymous
  describeLeaves pair path :=
    ToTensorStructSchema.describeLeaves pair.1 (path.push "fst") ++
      ToTensorStructSchema.describeLeaves pair.2 (path.push "snd")

instance {α : Type} [ToTensorStructSchema α] : ToTensorStructSchema (Array α) where
  typeName := Name.anonymous
  describeLeaves xs path := Id.run do
    let mut out : Array TensorLeafSpec := #[]
    for h : i in [:xs.size] do
      let x := xs[i]
      out := out ++ ToTensorStructSchema.describeLeaves x (path.pushIndex i)
    return out

instance {α : Type} [ToTensorStructSchema α] : ToTensorStructSchema (List α) where
  typeName := Name.anonymous
  describeLeaves xs path := describeListLeaves xs path

instance {n : Nat} {α : Type} [ToTensorStructSchema α] : ToTensorStructSchema (Vector α n) where
  typeName := Name.anonymous
  describeLeaves xs path := describeListLeaves xs.toList path

instance {α : Type} [ToTensorStructSchema α] : ToTensorStructSchema (Option α) where
  typeName := Name.anonymous
  describeLeaves x path :=
    match x with
    | some y => ToTensorStructSchema.describeLeaves y path
    | none => #[]

instance : ToTensorStructSchema Unit where
  describeLeaves _ _ := #[]

instance : ToTensorStructSchema Bool where
  typeName := Name.anonymous
  describeLeaves _ path := #[{ path := path, role := .static }]

instance : ToTensorStructSchema Float where
  typeName := Name.anonymous
  describeLeaves _ path := #[{ path := path, role := .static }]

instance : ToTensorStructSchema UInt8 where
  typeName := Name.anonymous
  describeLeaves _ path := #[{ path := path, role := .static }]

instance : ToTensorStructSchema UInt64 where
  typeName := Name.anonymous
  describeLeaves _ path := #[{ path := path, role := .static }]

instance : ToTensorStructSchema Nat where
  typeName := Name.anonymous
  describeLeaves _ path := #[{ path := path, role := .static }]

instance : ToTensorStructSchema Int where
  typeName := Name.anonymous
  describeLeaves _ path := #[{ path := path, role := .static }]

instance : ToTensorStructSchema String where
  typeName := Name.anonymous
  describeLeaves _ path := #[{ path := path, role := .static }]

private def leafSegmentOfName : Name → String
  | .anonymous => "_"
  | .str _ s => s
  | .num _ n => toString n

open Lean Elab Command Term Meta in
private def mkTensorStructSchemaInstanceCmd (typeName : Name) : CommandElabM Unit := do
  let env ← getEnv

  let some structInfo := getStructureInfo? env typeName
    | throwError "{typeName} is not a structure"

  let some (.inductInfo indInfo) := env.find? typeName
    | throwError "{typeName} is not an inductive type"

  let fieldNames := structInfo.fieldNames
  let fieldLeaves : Array (TSyntax `term) ← fieldNames.mapM fun fname => do
    let fieldLabel := leafSegmentOfName fname
    `(term|
      ToTensorStructSchema.describeLeaves x.$(mkIdent fname)
        (TensorLeafPath.push path $(Lean.quote fieldLabel)))

  let mut leavesExpr : TSyntax `term := ← `(term| (#[] : Array TensorLeafSpec))
  for fieldLeaf in fieldLeaves do
    leavesExpr := ← `(term| $leavesExpr ++ $fieldLeaf)

  let numParams := indInfo.numParams

  if numParams == 0 then
    let typeIdent := mkIdent typeName
    let instCmd ← `(command|
      instance : ToTensorStructSchema $typeIdent where
        typeName := $(Lean.quote typeName)
        describeLeaves x path := $leavesExpr
    )
    elabCommand instCmd
  else
    let instCmd ← liftTermElabM do
      Meta.forallTelescopeReducing indInfo.type fun params _ => do
        let paramBinders := params[:numParams]

        let binderStxs ← paramBinders.toArray.mapM fun param => do
          let paramDecl ← param.fvarId!.getDecl
          let paramName := paramDecl.userName
          let paramType ← Meta.inferType param
          let paramTypeStx ← PrettyPrinter.delab paramType
          `(bracketedBinder| {$(mkIdent paramName) : $paramTypeStx})

        let paramIdents ← paramBinders.toArray.mapM fun param => do
          let paramDecl ← param.fvarId!.getDecl
          pure (mkIdent paramDecl.userName)

        let appliedType ← `(@$(mkIdent typeName) $paramIdents*)

        `(command|
          instance $[$binderStxs]* : ToTensorStructSchema $appliedType where
            typeName := $(Lean.quote typeName)
            describeLeaves x path := $leavesExpr
        )

    elabCommand instCmd

open Lean Elab Command Deriving in
def mkToTensorStructSchemaHandler (typeNames : Array Name) : CommandElabM Bool := do
  if typeNames.isEmpty then
    return false
  for typeName in typeNames do
    mkTensorStructSchemaInstanceCmd typeName
  return true

open Lean Elab Command Term Meta in
private def mkTensorStructBuildInstanceCmd (typeName : Name) : CommandElabM Unit := do
  let env ← getEnv

  let some structInfo := getStructureInfo? env typeName
    | throwError "{typeName} is not a structure"

  let some (.inductInfo indInfo) := env.find? typeName
    | throwError "{typeName} is not an inductive type"

  let fieldNames := structInfo.fieldNames

  let buildBinds ← fieldNames.mapM fun fname => do
    let fnameId := mkIdent fname
    let fieldLabel := leafSegmentOfName fname
    `(doElem|
      let $fnameId ← TensorStructBuild.buildAt leaf
        (TensorLeafPath.push path $(Lean.quote fieldLabel)))

  let buildFields ← fieldNames.mapM fun fname => do
    let fnameId := mkIdent fname
    `(Lean.Parser.Term.structInstField| $fnameId:ident := $fnameId)

  let instCmd ← liftTermElabM do
    Meta.forallTelescopeReducing indInfo.type fun params _ => do
      let paramBinders := params[:indInfo.numParams]

      let binderStxs ← paramBinders.toArray.mapM fun param => do
        let paramDecl ← param.fvarId!.getDecl
        let paramTypeStx ← PrettyPrinter.delab (← Meta.inferType param)
        `(bracketedBinder| {$(mkIdent paramDecl.userName) : $paramTypeStx})

      let paramIdents ← paramBinders.toArray.mapM fun param => do
        pure (mkIdent (← param.fvarId!.getDecl).userName)

      let appliedType ← `(@$(mkIdent typeName) $paramIdents*)

      `(command|
        instance $[$binderStxs]* : TensorStructBuild $appliedType where
          buildAt leaf path := do
            $[$buildBinds:doElem]*
            pure { $[$buildFields:structInstField],* }
      )

  elabCommand instCmd

open Lean Elab Command Deriving in
def mkTensorStructBuildHandler (typeNames : Array Name) : CommandElabM Bool := do
  if typeNames.isEmpty then
    return false
  for typeName in typeNames do
    mkTensorStructBuildInstanceCmd typeName
  return true

open Lean Elab Deriving in
initialize
  registerDerivingHandler ``ToTensorStructSchema mkToTensorStructSchemaHandler
  registerDerivingHandler ``TensorStructBuild mkTensorStructBuildHandler

end Tyr
