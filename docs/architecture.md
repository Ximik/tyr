# Architecture

`lake exe CheckLayers` checks the import and `@[extern]` rules under Layers and FFI, and the rules under Namespaces.

## Layers
- `Tyr/Core` ← `Tyr/IO` ← `Tyr/Lib` ← `Tyr/Model`: a module imports only from its own layer or those to its left.
- Every module under `Tyr/` is in one of the four layers.
- `import Tyr` gives every module of `Tyr/Core`, `Tyr/IO` and `Tyr/Lib` outside `Tyr/Core/FFI/`, and no `Tyr/Model` module. A model is imported by its own module.
- `lake build Tyr` builds `Tyr.lean` and every `Tyr/Model` module (`globs` in `lakefile.lean`).

## Namespaces
- A constant declared in `Tyr/<layer>/<D>/…` or `Tyr/<layer>/<D>.lean` is named `Tyr.<D>.…`; in `Tyr/Core`, `Tyr.…`.
- Exception: a function in the namespace of a type declared in another module (`Tyr.Tensor.saveSafeTensor`, `Nat.ceilDiv`).

## FFI
- `@[extern]` only in `Tyr/Core/FFI/`.
- `Tyr/Core/FFI/` imports nothing else from `Tyr`.
- TO BE DONE: `!` operations only in `Tyr/Core/FFI/`.

## Shape
- Shape arithmetic only in `Tyr/Core/Shape/`.
- `Shape.foo` gives the result shape; its admission is a decidable `Shape.FooCompatible : … → Prop`.
