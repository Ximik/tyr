# TensorStruct: traversable indexed tensor trees

`Tyr.TensorStruct` provides generic traversal of model parameters and state.
Every tensor leaf retains its complete `StaticSpec`: shape, dtype, and concrete
device. Optimizers, checkpointing, and AD can operate over parameter structures
without erasing those indices.

## Traversal contract

The three methods have the following signatures:

```lean
class TensorStruct (α : Type) where
  map : (∀ {σ}, Tensor σ → Tensor σ) → α → α
  mapM {m : Type → Type} [Monad m] : (∀ {σ}, Tensor σ → m (Tensor σ)) → α → m α
  fold {β : Type} : (∀ {σ}, Tensor σ → β → β) → β → α → β
```

Combining two trees leaf by leaf is a separate class, with the leaf evidence of
`TensorStructFor P`:

```lean
class TensorStructZip (P : StaticSpec → Prop) (α : Type) where
  zipWith : (∀ {σ}, P σ → Tensor σ → Tensor σ → Tensor σ) → α → α → α
```

It exists only for types whose structure the type fixes, so two values always
have matching leaves; `FloatingTensorStructZip` is its real floating form.

The leaf function is polymorphic over the specification. A traversal can visit
many different shapes and dtypes, but `map` cannot silently change a leaf's
specification. `mapM` supports effectful operations such as checked loading.
`fold` summarizes the leaves.

The indexed tensor instance is defined in `Tyr.Core.TensorStruct`. Import
`Tyr.Core.TensorStruct.Derive` to use the deriving handler, or import the `Tyr` umbrella.

## Deriving parameter trees

```lean
import Tyr.Core.TensorStruct.Derive
open Tyr

structure LinearParameters (inDim outDim : UInt64) where
  weight : Tensor { shape := #[outDim, inDim], dtype := .Float32, device := .CPU }
  bias : Tensor { shape := #[outDim], dtype := .Float32, device := .CPU }
  name : Static String
  deriving TensorStruct

def initialized : LinearParameters 3 2 := {
  weight := Tensor.ones #[2, 3]
  bias := Tensor.zeros #[2]
  name := "projection"
}

example : TensorStruct.count initialized = 2 := rfl
```

The handler delegates each field to its own instance. Each field must therefore
have a suitable traversal instance. `deriving Model` additionally derives
`ToTensorStructSchema` and `TensorStructFlatten`.
Generated schemas retain tensor metadata and distinguish parameter participation.

`TensorStructFlatten.flatten` lists the tensor leaves, each with its path of
field names and container positions. `deriving TensorStructBuild` gives the
converse for a type that determines its own structure (tensors, `Select`,
`When`, `IndexedList` and structures of them, not `Array`, `List` or `Option`):
`TensorStructBuild.build` constructs the value by asking for each leaf by
path. A function from paths to names turns the pair into loading and saving a
checkpoint under another naming scheme.

## Containers and traversal policies

| Container | Behavior |
| --- | --- |
| `Tensor σ` | One indexed leaf |
| `ShapePackedTensor dtype device` | Existential shape with a fixed dtype and concrete device; no zip |
| `Array α`, `List α` | Elementwise traversal; no zip |
| `Vector α n` (core) | Length-indexed traversal and zip |
| `Option α` | Traverses `some`; mismatched zip variants yield `none` |
| `Select α β b` | Holds `α` or `β` as `b` says; two values of one type zip without a mismatch case |
| `When α b` | `Select Unit α b`: an `α` when `b` holds, nothing otherwise |
| `IndexedList α start count` | Element `i` has type `α i`; traversal and zip by position |
| `Static α` | Skipped by all tensor traversals |
| `Frozen σ` | Wraps `Tensor σ`; ordinary traversal still visits it |

`Static` is appropriate for names and configuration. Common scalar metadata types
also have no-tensor instances. `Frozen` describes intended participation but does
not make ordinary `TensorStruct.map` skip a tensor. An optimizer must honor its
participation policy; wrapping a value alone does not prevent arbitrary updates.

Core `Vector α n` stores an array with a proof of its length. Use it when the number of layers or states is known. It checks the outer count;
nested runtime-dependent structures can still need their own checks.

## Utilities

All utilities below require `[TensorStruct α]`:

- `count` counts tensor leaves.
- `grads : α → IO α` obtains an independent gradient snapshot tree;
  `zeroGrads : α → IO Unit` clears the parameters' accumulated gradients.
  Its optional `setToNone` argument defaults to true to release their storage;
  false zeros existing gradient buffers.
- `detach : α → α` removes graph participation explicitly.
- `requiresGrad : α → Bool → IO α` changes autograd flags.
- `makeLeafParams : α → IO α` creates independent trainable leaves.
- `grad` computes a vector-Jacobian product for all leaves in one native call,
  returns a tree in IO, and releases saved intermediates by default. It accepts
  the same `retainGraph` and `createGraph` options as `Tensor.grad`.
- `functionalGrad` differentiates a scalar function using private temporary leaves
  and returns detached first derivatives without accumulating parameter gradients.
  Its private backward traversal releases saved intermediates.
- `scale`, `add`, and `sub` transform matching parameter trees.
- `all` and `any` evaluate specification-polymorphic leaf predicates.

Generic scalar scaling requires `FloatingTensorStruct` evidence and uses ordinary
typed arithmetic. It does not convert a promoted result back to the input dtype.
A traversal preserves indices, not unique storage ownership; use explicit
allocation/copy APIs when independent mutable storage is required.

## Casting to a destination type tree

`TensorStruct.castTo TargetType source` uses each tensor specification in the
destination Lean type to choose its dtype and device. The result has `TargetType`;
each leaf keeps its shape, and container lengths and `Static`/`Frozen` roles are
preserved. Dtype and device changes happen together in one native conversion.
Validation and native conversion errors report the affected field or index.

Import `Tyr.Core.TensorStruct.Cast` for supported leaf and container conversions.
`deriving TensorStruct` and `deriving Model` automatically provide casts between
parameterizations of the same record. Each corresponding field must have a
`TensorTreeCast` instance; ordinary `map` and `mapM` still preserve every leaf's
complete specification. Conversion happens only when `castTo` is explicitly called.

For different record types, import `Tyr.Core.TensorStruct.DeriveCast` and declare
`derive_tensor_tree_cast SourceType => TargetType`. This matches fields by name
and order without allocating a destination template. See the
[complete record example](typed.md#models-differentiation-and-persistence).

Both forms preserve metadata and reject tensor shape changes. Automatic deriving
supports dependent type parameters; fields whose types depend on earlier field
values require a manual cast instance.

## Persistence and AD

`Tyr.Checkpoint.saveParams` traverses a tree to write its leaves.
`loadParams` uses a template tree to supply each leaf's full specification and
loads exact stored shapes. Stored tensor-count, dtype, and shape mismatches are
errors. The caller can choose whether loaded tensors become trainable parameters.

Schema and flattening support lives in `Tyr.Core.TensorStruct.Schema`. See
[serialization](../serialization.md).

## Related guides

- [Tensor operations](tensors.md)
- [Specifications and validation](typed.md)
- [Modules](../modules.md)
- [Optimization](../optimization.md)
