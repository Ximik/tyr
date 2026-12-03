import Lean

open Lean

/-- What a declaration of type `type` returns once applied to all its
arguments: `IO`, `Except` (whose error must be a `String`), `NoReturn` (a type
variable of the declaration, of which native code cannot construct a value) or
`pure`. Definitions are unfolded, so an alias cannot hide `IO` or `Except`. -/
partial def resultKind (env : Environment) (type : Expr) : Except String String :=
  kind (result type)
where
  result : Expr → Expr
    | .forallE _ _ body _ => result body
    | e => e.consumeMData
  kind (e : Expr) : Except String String :=
    match e.getAppFn with
    | .bvar _ => if e.isBVar then pure "NoReturn" else throw "result is an applied type variable"
    | .const ``IO _ => pure "IO"
    | .const ``Except _ =>
      if e.getAppArgs[0]? == some (.const ``String []) then pure "Except"
      else throw "Except result whose error is not a String"
    | .const ``EIO _ | .const ``BaseIO _ => throw "EIO or BaseIO result, which ioCall does not construct"
    | .const name levels =>
      match env.find? name with
      | some (.defnInfo info) =>
        kind ((info.value.instantiateLevelParams info.levelParams levels).beta e.getAppArgs).consumeMData
      | _ => pure "pure"
    | _ => pure "pure"
