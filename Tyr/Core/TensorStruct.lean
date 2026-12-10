import Tyr.Core.Typed.Neural

/-!
# Tyr.Core.TensorStruct

`Tyr.Core.TensorStruct` defines Tyr's tensor-tree abstraction: a uniform way to traverse,
transform, and combine nested parameter/state structures that contain tensors.
Conceptually, it is similar to JAX PyTrees, specialized for Tyr's indexed `Tensor σ`.

In practice, this is the foundation that lets training, checkpointing, optimizers,
and model utilities operate generically over arbitrary model parameter types.

## Why This Exists

Real models are not single tensors: they are nested structures of tensors plus metadata
(configuration, counters, cached values, optional branches, arrays/lists of blocks, etc.).
`TensorStruct` gives one common interface for these structures so higher-level code can be
written once and reused across many models.

## Major Components

- `TensorStruct`: typeclass with three core operations over tensor leaves:
  `map`, `mapM`, and `fold`.
- `TensorStructFor P`: the same traversals with evidence that every visited
  leaf satisfies `P`; `FloatingTensorStruct` supplies real floating arithmetic.
- `TensorStructZip P`: `zipWith`, combining two trees leaf by leaf. Only types
  that fix their structure have it, so two values always have matching leaves.
- `Static α`: marks non-tensor metadata that should be skipped during traversal.
- `Frozen σ`: marks tensor fields that should remain in the structure but are typically
  treated as non-trainable.
- `Vector α n` (core): instances for length-indexed containers, including `zipWith`.
- `TensorStruct` utilities: `count`, `grads`, `zeroGrads`, `detach`,
  `requiresGrad`, `makeLeafParams`, `scale`, `add`, `sub`.
- `TensorStruct.castTo`: explicit conversion to a destination tensor-tree type
  (provided by `Tyr.Core.TensorStruct.Cast`).

## Traversal Semantics

At a high level:

- `map` applies a pure tensor-to-tensor transform at every tensor leaf.
- `mapM` is the monadic form, useful for device moves and IO-backed transforms.
- `zipWith` (`TensorStructZip`) combines two structures with the same shape-of-structure.
- `fold` reduces all tensor leaves into a summary value.

Wrapper behavior:

- `Static α` is ignored by tensor transforms (passed through unchanged).
- `Frozen σ` still traverses as a tensor leaf, but can be treated specially by your logic.

## Required Import for Deriving and Tensor Leaves

This module defines the `TensorStruct` class and instances for containers
(`Array`, `List`, `Vector`, `Option`), wrappers (`Static`, `Frozen`), and
scalars, including indexed `Tensor σ` leaves. The `deriving TensorStruct`
handler lives in `Tyr.Core.TensorStruct.Derive`, so import that module when deriving
instances. Deriving also supplies conditional `TensorStructFor` instances and
`TensorTreeCast` between parameterizations of the same record, recursively using
the corresponding field capabilities and conversions.
Traversal callbacks preserve each leaf's complete `StaticSpec` index. A map
cannot change a leaf's shape, dtype or device. Use `TensorStruct.castTo` with an
explicit destination type to convert dtype or device; shape changes are rejected.

## Examples

### 1) Define TensorStruct-aware model parameters

```lean
import Tyr.Core.TensorStruct.Derive

open Tyr

structure LinearParams (inDim outDim : Nat) where
  weight : Tensor { shape := #[outDim, inDim], dtype := .Float32, device := .CPU }
  bias : Tensor { shape := #[outDim], dtype := .Float32, device := .CPU }
  name : Static String
  runningMean : Frozen { shape := #[outDim], dtype := .Float32, device := .CPU }
  deriving TensorStruct
```

### 2) Generic transformations over nested parameter trees

```lean
open Tyr

def detachAll [TensorStruct α] (x : α) : α :=
  TensorStruct.map Tensor.detach x

def clearGradsM [TensorStruct α] (x : α) : IO Unit :=
  TensorStruct.zeroGrads x

def prepareForTraining [TensorStruct α] (x : α) : IO α := do
  let params ← TensorStruct.makeLeafParams x
  TensorStruct.zeroGrads params
  pure params

def tensorLeafCount [TensorStruct α] (x : α) : Nat :=
  TensorStruct.count x
```

### 3) Summarize parameter trees with `fold`

```lean
open Tyr

-- Total number of scalar elements across all tensor leaves.
def numScalars [TensorStruct α] (x : α) : Nat :=
  TensorStruct.fold (fun {σ} _ acc => acc + Shape.numel σ.shape) 0 x
```

### 4) Combine structures elementwise

```lean
open Tyr

def averageParams [FloatingTensorStruct α] [FloatingTensorStructZip α] (a b : α) : α :=
  TensorStruct.scale (TensorStruct.add a b) 0.5
```

### 5) Combine leaf by leaf through `Vector`

```lean
open Tyr

def blendVec {n : Nat} [FloatingTensorStructZip α] (a b : Vector α n) : Vector α n :=
  FloatingTensorStruct.zipWith (fun a b => Tensor.add a b) a b
```

`Array` and `List` have no `zipWith`: their length is not in the type.

## Scope

This module provides the core traversal semantics and foundational container instances.
Higher-level model code should usually depend on these abstractions (often via `import Tyr`)
rather than writing tensor-tree plumbing by hand. This is the layer that enables model-agnostic
training loops, optimizer state transforms, and checkpoint load/save pipelines.
-/

namespace Tyr

/-! ## Static and Frozen Wrappers

These wrapper types control how fields are handled during tensor tree traversal:
- `Static α`: Non-tensor data that should be completely skipped (e.g., config, hyperparameters)
- `Frozen σ`: Tensor that participates in forward pass but not in gradient updates
-/

/-- Non-tensor static data that should be skipped during traversal.
    Use this for configuration, hyperparameters, or any non-tensor metadata. -/
structure Static (α : Type) where
  val : α
  deriving Repr, BEq, Hashable

/-- Coercion from α to Static α -/
instance : Coe α (Static α) := ⟨Static.mk⟩

/-- A frozen (non-trainable) tensor parameter.
    Participates in forward pass but gradients are not tracked for optimization. -/
structure Frozen (σ : StaticSpec) where
  tensor : Tensor σ

namespace Frozen

def map {σ : StaticSpec} (f : Tensor σ → Tensor σ) (fr : Frozen σ) : Frozen σ :=
  { tensor := f fr.tensor }

def get {σ : StaticSpec} (fr : Frozen σ) : Tensor σ := fr.tensor

end Frozen

/-- Mark an indexed tensor as a frozen parameter. -/
instance {σ : StaticSpec} : Coe (Tensor σ) (Frozen σ) := ⟨Frozen.mk⟩

/-! ## Leaf paths and roles -/

/-- One step of a path: a structure field or a position in a container. -/
inductive TensorLeafSegment where
  | field (name : String)
  | index (idx : Nat)
  deriving Repr, BEq, DecidableEq

/-- Path to a structural leaf inside a `TensorStruct` value. -/
structure TensorLeafPath where
  segments : Array TensorLeafSegment := #[]
  deriving Repr, BEq, DecidableEq

namespace TensorLeafPath

def push (path : TensorLeafPath) (segment : String) : TensorLeafPath :=
  { segments := path.segments.push (.field segment) }

def pushIndex (path : TensorLeafPath) (idx : Nat) : TensorLeafPath :=
  { segments := path.segments.push (.index idx) }

def toString (path : TensorLeafPath) : String :=
  path.segments.foldl (init := "") fun acc segment =>
    match segment with
    | .index idx => acc ++ s!"[{idx}]"
    | .field name => if acc.isEmpty then name else acc ++ "." ++ name

instance : ToString TensorLeafPath := ⟨TensorLeafPath.toString⟩

end TensorLeafPath

/-- Differentiation role for one structural leaf. -/
inductive TensorLeafRole where
  | diff
  | static
  | frozen
  deriving Repr, BEq, DecidableEq

/-! ## TensorStruct Typeclass

A typeclass for structures that contain tensors, enabling generic traversal
and transformation of all tensors in the structure. This is similar to
JAX's PyTree concept or Equinox's filtered transformations.
-/

/-- A marker class for deriving all Tyr structural instances at once.
    Use `deriving Model` to derive TensorStruct and ToTensorStructSchema. -/
class Model (α : Type)

/-- A typeclass for structures that contain tensors.
    Allows generic traversal and transformation of all tensors in the structure. -/
class TensorStruct (α : Type) where
  -- Map a function over all tensors
  map : (∀ {σ}, Tensor σ → Tensor σ) → α → α
  -- Monadic map (e.g., for initialization with IO)
  mapM {m : Type → Type} [Monad m] : (∀ {σ}, Tensor σ → m (Tensor σ)) → α → m α
  -- Fold over tensors
  fold {β : Type} : (∀ {σ}, Tensor σ → β → β) → β → α → β
  /-- `mapM` in which every leaf comes with its role and its path: `role` and
  `path` are those of the value itself. Below a value's path a field is named
  by its name, a position in a container by its number, and a constructor of
  a type with several by its name before its fields. `Option` alone names
  nothing: the leaves of `some x` are at the paths of `x`. -/
  mapAtM {m : Type → Type} [Monad m] :
      (∀ {σ}, TensorLeafRole → TensorLeafPath → Tensor σ → m (Tensor σ)) →
      TensorLeafRole → TensorLeafPath → α → m α
  /-- `fold` in which every leaf comes with its role and its path, as in `mapAtM`. -/
  foldAt {β : Type} :
      (∀ {σ}, TensorLeafRole → TensorLeafPath → Tensor σ → β → β) →
      TensorLeafRole → TensorLeafPath → β → α → β

/-- A tensor-tree traversal whose leaves all satisfy `P`. Every callback receives
the evidence for its actual leaf index. This is separate from `TensorStruct`:
structural traversal alone does not justify arithmetic on arbitrary dtypes. -/
class TensorStructFor (P : StaticSpec → Prop) (α : Type) where
  map : (∀ {σ}, P σ → Tensor σ → Tensor σ) → α → α
  mapM {m : Type → Type} [Monad m] :
    (∀ {σ}, P σ → Tensor σ → m (Tensor σ)) → α → m α
  fold {β : Type} : (∀ {σ}, P σ → Tensor σ → β → β) → β → α → β

/-- Combine two tensor trees of the same structure leaf by leaf, every leaf
satisfying `P`. Only trees whose structure the type fixes have an instance:
`Array`, `List`, `ShapePackedTensor` and `SomeDTypeTensor` have none, because two
values of those types can differ in length, shape or dtype. -/
class TensorStructZip (P : StaticSpec → Prop) (α : Type) where
  zipWith : (∀ {σ}, P σ → Tensor σ → Tensor σ → Tensor σ) → α → α → α

/-- Package arbitrary leaf predicates for instance search, independently of
whether the predicate itself is declared as a typeclass. -/
class TensorStructFor.Fact (proposition : Prop) : Prop where
  out : proposition

/-- Tensor trees whose traversed leaves use standard real floating dtypes.
Frozen leaves participate, while Static metadata remains outside the constraint. -/
abbrev FloatingTensorStruct (α : Type) :=
  TensorStructFor (fun σ => DType.RealFloating σ.dtype) α

/-- Tensor trees of standard real floating leaves that can be combined leaf by leaf. -/
abbrev FloatingTensorStructZip (α : Type) :=
  TensorStructZip (fun σ => DType.RealFloating σ.dtype) α

instance {dtype : DType} [proof : DType.RealFloating dtype] :
    TensorStructFor.Fact (DType.RealFloating dtype) := ⟨proof⟩

namespace FloatingTensorStruct

/-- Traverse floating leaves with their dtype capability installed locally. -/
def map [FloatingTensorStruct α]
    (f : ∀ {σ}, [DType.RealFloating σ.dtype] → Tensor σ → Tensor σ) : α → α :=
  TensorStructFor.map (P := fun σ => DType.RealFloating σ.dtype)
    (fun {σ} proof tensor => @f σ proof tensor)

def mapM {m : Type → Type} [Monad m] [FloatingTensorStruct α]
    (f : ∀ {σ}, [DType.RealFloating σ.dtype] → Tensor σ → m (Tensor σ)) : α → m α :=
  TensorStructFor.mapM (P := fun σ => DType.RealFloating σ.dtype)
    (fun {σ} proof tensor => @f σ proof tensor)

def zipWith [FloatingTensorStructZip α]
    (f : ∀ {σ}, [DType.RealFloating σ.dtype] → Tensor σ → Tensor σ → Tensor σ) :
    α → α → α :=
  TensorStructZip.zipWith (P := fun σ => DType.RealFloating σ.dtype)
    (fun {σ} proof lhs rhs => @f σ proof lhs rhs)

def fold [FloatingTensorStruct α]
    (f : ∀ {σ}, [DType.RealFloating σ.dtype] → Tensor σ → β → β) : β → α → β :=
  TensorStructFor.fold (P := fun σ => DType.RealFloating σ.dtype)
    (fun {σ} proof tensor initial => @f σ proof tensor initial)

end FloatingTensorStruct

instance {σ : StaticSpec} : TensorStruct (Tensor σ) where
  map f tensor := f tensor
  mapM f tensor := f tensor
  fold f init tensor := f tensor init
  mapAtM f role path tensor := f role path tensor
  foldAt f role path init tensor := f role path tensor init

/-- A heterogeneous shape carrier whose leaves retain their dtype and concrete device. -/
abbrev ShapePackedTensor (dtype : DType) (device : Device) :=
  Sigma fun shape : Shape => Tensor { shape, dtype, device }

instance {dtype : DType} {device : Device} : TensorStruct (ShapePackedTensor dtype device) where
  map f x := ⟨x.1, f x.2⟩
  mapM f x := do pure ⟨x.1, ← f x.2⟩
  fold f initial x := f x.2 initial
  mapAtM f role path x := do pure ⟨x.1, ← f role path x.2⟩
  foldAt f role path initial x := f role path x.2 initial

/-- Existential dtypes remain exact during traversals. -/
instance {shape : Shape} {device : Device} : TensorStruct (SomeDTypeTensor shape device) where
  map f x := ⟨x.1, f x.2⟩
  mapM f x := do pure ⟨x.1, ← f x.2⟩
  fold f initial x := f x.2 initial
  mapAtM f role path x := do pure ⟨x.1, ← f role path x.2⟩
  foldAt f role path initial x := f role path x.2 initial

/-! ## Container Instances -/

/-- Product trees preserve independent leaf positions, including equal values. -/
instance [TensorStruct α] [TensorStruct β] : TensorStruct (α × β) where
  map f value := (TensorStruct.map f value.1, TensorStruct.map f value.2)
  mapM f value := do
    pure (← TensorStruct.mapM f value.1, ← TensorStruct.mapM f value.2)
  fold f initial value :=
    TensorStruct.fold f (TensorStruct.fold f initial value.1) value.2
  mapAtM f role path value := do
    pure (← TensorStruct.mapAtM f role (path.push "fst") value.1,
      ← TensorStruct.mapAtM f role (path.push "snd") value.2)
  foldAt f role path initial value :=
    TensorStruct.foldAt f role (path.push "snd")
      (TensorStruct.foldAt f role (path.push "fst") initial value.1) value.2

instance {α : Type} [TensorStruct α] : TensorStruct (Array α) where
  map f arr := arr.map (TensorStruct.map f)
  mapM f arr := arr.mapM (TensorStruct.mapM f)
  fold f init arr := arr.foldl (fun acc x => TensorStruct.fold f acc x) init
  mapAtM f role path arr := arr.mapIdxM fun i x => TensorStruct.mapAtM f role (path.pushIndex i) x
  foldAt f role path init arr :=
    (arr.foldl (fun (acc, i) x => (TensorStruct.foldAt f role (path.pushIndex i) acc x, i + 1)) (init, 0)).1

instance {α : Type} [TensorStruct α] : TensorStruct (List α) where
  map f l := l.map (TensorStruct.map f)
  mapM f l := l.mapM (TensorStruct.mapM f)
  fold f init l := l.foldl (fun acc x => TensorStruct.fold f acc x) init
  mapAtM f role path l := l.mapIdxM fun i x => TensorStruct.mapAtM f role (path.pushIndex i) x
  foldAt f role path init l :=
    (l.foldl (fun (acc, i) x => (TensorStruct.foldAt f role (path.pushIndex i) acc x, i + 1)) (init, 0)).1

instance {n : Nat} {α : Type} [TensorStruct α] : TensorStruct (Vector α n) where
  map f v := v.map (TensorStruct.map f)
  mapM f v := v.mapM (TensorStruct.mapM f)
  fold f init v := v.foldl (fun acc x => TensorStruct.fold f acc x) init
  mapAtM f role path v := v.mapIdxM fun i x => TensorStruct.mapAtM f role (path.pushIndex i) x
  foldAt f role path init v :=
    (v.foldl (fun (acc, i) x => (TensorStruct.foldAt f role (path.pushIndex i) acc x, i + 1)) (init, 0)).1

instance {α : Type} [TensorStruct α] : TensorStruct (Option α) where
  map f opt := opt.map (TensorStruct.map f)
  mapM f opt := match opt with
    | some x => do let x' ← TensorStruct.mapM f x; return some x'
    | none => return none
  fold f init opt := match opt with
    | some x => TensorStruct.fold f init x
    | none => init
  mapAtM f role path opt := match opt with
    | some x => do return some (← TensorStruct.mapAtM f role path x)
    | none => return none
  foldAt f role path init opt := match opt with
    | some x => TensorStruct.foldAt f role path init x
    | none => init

/-- Static values are completely skipped during TensorStruct traversal -/
instance {α : Type} : TensorStruct (Static α) where
  map _ s := s
  mapM _ s := pure s
  fold _ init _ := init
  mapAtM _ _ _ s := pure s
  foldAt _ _ _ init _ := init

/-- Frozen tensors are traversed (for forward pass) but can be filtered out for gradients -/
instance {σ : StaticSpec} : TensorStruct (Frozen σ) where
  map f fr := { tensor := TensorStruct.map f fr.tensor }
  mapM f fr := do pure { tensor := ← TensorStruct.mapM f fr.tensor }
  fold f init fr := TensorStruct.fold f init fr.tensor
  mapAtM f _ path fr := do pure { tensor := ← f .frozen path fr.tensor }
  foldAt f _ path init fr := f .frozen path fr.tensor init

/-! ## TensorStruct Instances for Basic Types

Basic types contain no tensors, so they are passed through unchanged.
This allows structures with mixed tensor and non-tensor fields to derive TensorStruct.
-/

instance : TensorStruct Unit where
  map _ u := u
  mapM _ u := pure u
  fold _ init _ := init
  mapAtM _ _ _ u := pure u
  foldAt _ _ _ init _ := init

instance : TensorStruct Bool where
  map _ b := b
  mapM _ b := pure b
  fold _ init _ := init
  mapAtM _ _ _ b := pure b
  foldAt _ _ _ init _ := init

instance : TensorStruct Float where
  map _ x := x
  mapM _ x := pure x
  fold _ init _ := init
  mapAtM _ _ _ x := pure x
  foldAt _ _ _ init _ := init

instance : TensorStruct UInt8 where
  map _ x := x
  mapM _ x := pure x
  fold _ init _ := init
  mapAtM _ _ _ x := pure x
  foldAt _ _ _ init _ := init

instance : TensorStruct UInt64 where
  map _ x := x
  mapM _ x := pure x
  fold _ init _ := init
  mapAtM _ _ _ x := pure x
  foldAt _ _ _ init _ := init

instance : TensorStruct Nat where
  map _ x := x
  mapM _ x := pure x
  fold _ init _ := init
  mapAtM _ _ _ x := pure x
  foldAt _ _ _ init _ := init

instance : TensorStruct Int where
  map _ x := x
  mapM _ x := pure x
  fold _ init _ := init
  mapAtM _ _ _ x := pure x
  foldAt _ _ _ init _ := init

instance : TensorStruct String where
  map _ s := s
  mapM _ s := pure s
  fold _ init _ := init
  mapAtM _ _ _ s := pure s
  foldAt _ _ _ init _ := init

/-! ## Capability-aware traversals

Container instances preserve the ordinary traversal's order and metadata policy.
Existential indices require evidence for every index the container can contain;
discovering a dtype at runtime does not create floating arithmetic evidence.
-/

instance {P : StaticSpec → Prop} {σ : StaticSpec} [proof : TensorStructFor.Fact (P σ)] :
    TensorStructFor P (Tensor σ) where
  map f tensor := f proof.out tensor
  mapM f tensor := f proof.out tensor
  fold f initial tensor := f proof.out tensor initial

instance {P : StaticSpec → Prop} {dtype : DType} {device : Device}
    [proof : ∀ shape, TensorStructFor.Fact (P ⟨shape, dtype, device⟩)] :
    TensorStructFor P (ShapePackedTensor dtype device) where
  map f tensor := ⟨tensor.1, f (proof tensor.1).out tensor.2⟩
  mapM f tensor := do pure ⟨tensor.1, ← f (proof tensor.1).out tensor.2⟩
  fold f initial tensor := f (proof tensor.1).out tensor.2 initial

instance {P : StaticSpec → Prop} {shape : Shape} {device : Device}
    [proof : ∀ dtype : DType, TensorStructFor.Fact (P ⟨shape, dtype, device⟩)] :
    TensorStructFor P (SomeDTypeTensor shape device) where
  map f tensor := ⟨tensor.1, f (proof tensor.1).out tensor.2⟩
  mapM f tensor := do pure ⟨tensor.1, ← f (proof tensor.1).out tensor.2⟩
  fold f initial tensor := f (proof tensor.1).out tensor.2 initial

instance {P : StaticSpec → Prop} [TensorStructFor P α] [TensorStructFor P β] :
    TensorStructFor P (α × β) where
  map f value := (TensorStructFor.map f value.1, TensorStructFor.map f value.2)
  mapM f value := do
    pure (← TensorStructFor.mapM f value.1, ← TensorStructFor.mapM f value.2)
  fold f initial value :=
    TensorStructFor.fold f (TensorStructFor.fold f initial value.1) value.2

instance {P : StaticSpec → Prop} [TensorStructFor P α] : TensorStructFor P (Array α) where
  map f values := values.map (TensorStructFor.map f)
  mapM f values := values.mapM (TensorStructFor.mapM f)
  fold f initial values := values.foldl (fun acc value => TensorStructFor.fold f acc value) initial

instance {P : StaticSpec → Prop} [TensorStructFor P α] : TensorStructFor P (List α) where
  map f values := values.map (TensorStructFor.map f)
  mapM f values := values.mapM (TensorStructFor.mapM f)
  fold f initial values := values.foldl (fun acc value => TensorStructFor.fold f acc value) initial

instance {P : StaticSpec → Prop} {n : Nat} [TensorStructFor P α] :
    TensorStructFor P (Vector α n) where
  map f values := values.map (TensorStructFor.map f)
  mapM f values := values.mapM (TensorStructFor.mapM f)
  fold f initial values := values.foldl
    (fun acc value => TensorStructFor.fold f acc value) initial

instance {P : StaticSpec → Prop} [TensorStructFor P α] : TensorStructFor P (Option α) where
  map f value := value.map (TensorStructFor.map f)
  mapM f value := match value with
    | some value => do pure (some (← TensorStructFor.mapM f value))
    | none => pure none
  fold f initial value := match value with
    | some value => TensorStructFor.fold f initial value
    | none => initial

instance {P : StaticSpec → Prop} {σ : StaticSpec} [TensorStructFor.Fact (P σ)] :
    TensorStructFor P (Frozen σ) where
  map f value := ⟨TensorStructFor.map f value.tensor⟩
  mapM f value := do pure ⟨← TensorStructFor.mapM f value.tensor⟩
  fold f initial value := TensorStructFor.fold f initial value.tensor

@[reducible] private def metadataTraversal (P : StaticSpec → Prop) (α : Type) : TensorStructFor P α where
  map _ value := value
  mapM _ value := pure value
  fold _ initial _ := initial

instance {P : StaticSpec → Prop} : TensorStructFor P (Static α) := metadataTraversal P _
instance {P : StaticSpec → Prop} : TensorStructFor P Unit := metadataTraversal P _
instance {P : StaticSpec → Prop} : TensorStructFor P Bool := metadataTraversal P _
instance {P : StaticSpec → Prop} : TensorStructFor P Float := metadataTraversal P _
instance {P : StaticSpec → Prop} : TensorStructFor P UInt8 := metadataTraversal P _
instance {P : StaticSpec → Prop} : TensorStructFor P UInt64 := metadataTraversal P _
instance {P : StaticSpec → Prop} : TensorStructFor P Nat := metadataTraversal P _
instance {P : StaticSpec → Prop} : TensorStructFor P Int := metadataTraversal P _
instance {P : StaticSpec → Prop} : TensorStructFor P String := metadataTraversal P _

/-! ## Leafwise combination -/

instance {P : StaticSpec → Prop} {σ : StaticSpec} [proof : TensorStructFor.Fact (P σ)] :
    TensorStructZip P (Tensor σ) where
  zipWith f lhs rhs := f proof.out lhs rhs

instance {P : StaticSpec → Prop} [TensorStructZip P α] [TensorStructZip P β] :
    TensorStructZip P (α × β) where
  zipWith f lhs rhs := (TensorStructZip.zipWith f lhs.1 rhs.1, TensorStructZip.zipWith f lhs.2 rhs.2)

instance {P : StaticSpec → Prop} {n : Nat} [TensorStructZip P α] : TensorStructZip P (Vector α n) where
  zipWith f lhs rhs := Vector.zipWith (TensorStructZip.zipWith f) lhs rhs

instance {P : StaticSpec → Prop} {σ : StaticSpec} [TensorStructFor.Fact (P σ)] :
    TensorStructZip P (Frozen σ) where
  zipWith f lhs rhs := ⟨TensorStructZip.zipWith f lhs.tensor rhs.tensor⟩

@[reducible] private def metadataZip (P : StaticSpec → Prop) (α : Type) : TensorStructZip P α where
  zipWith _ lhs _ := lhs

instance {P : StaticSpec → Prop} : TensorStructZip P (Static α) := metadataZip P _
instance {P : StaticSpec → Prop} : TensorStructZip P Unit := metadataZip P _
instance {P : StaticSpec → Prop} : TensorStructZip P Bool := metadataZip P _
instance {P : StaticSpec → Prop} : TensorStructZip P Float := metadataZip P _
instance {P : StaticSpec → Prop} : TensorStructZip P UInt8 := metadataZip P _
instance {P : StaticSpec → Prop} : TensorStructZip P UInt64 := metadataZip P _
instance {P : StaticSpec → Prop} : TensorStructZip P Nat := metadataZip P _
instance {P : StaticSpec → Prop} : TensorStructZip P Int := metadataZip P _
instance {P : StaticSpec → Prop} : TensorStructZip P String := metadataZip P _

/-! ## TensorStruct Utility Methods

Convenient operations for common tensor tree manipulations.
-/

namespace TensorStruct

/-- Count the number of tensor leaves in the structure -/
def count [TensorStruct α] (model : α) : Nat :=
  fold (fun _ n => n + 1) 0 model

/-- Read independent gradient snapshots for all tensors in the structure. -/
def grads [TensorStruct α] (model : α) : IO α :=
  mapM Tensor.gradOf model

/-- Clear all accumulated gradients, releasing their buffers by default. -/
def zeroGrads [TensorStruct α] (model : α) (setToNone : Bool := true) : IO Unit := do
  let _ ← mapM (fun t => do Tensor.zeroGrad t setToNone; pure t) model
  pure ()

/-- Detach all tensors from the computation graph -/
def detach [TensorStruct α] (model : α) : α :=
  map Tensor.detach model

/-- Set autograd flags through the effectful parameter boundary. -/
def requiresGrad [TensorStruct α] (model : α) (b : Bool) : IO α :=
  mapM (fun t => Tensor.setRequiresGrad t b) model

/-- Create independent trainable leaf parameters throughout a tensor tree. -/
def makeLeafParams [TensorStruct α] (model : α) : IO α :=
  mapM Tensor.parameter model

/-- Rebuild a tree with checked native leaves in traversal order. The stateful
    traversal avoids relying on `fold` and `mapM` having matching instances. -/
private def rawLeaves [TensorStruct α] (value : α) : Array RawTensor :=
  ((mapM (m := StateM (Array RawTensor)) (fun tensor => do
    modify (·.push tensor.raw)
    pure tensor) value).run #[]).2

private def withRawLeaves [TensorStruct α] (template : α) (leaves : Array RawTensor) : α :=
  ((mapM (m := StateM Nat) (fun {σ} _ => do
    let index ← get
    set (index + 1)
    pure (match leaves[index]? with
      | none => nativeInvariantFailure s!"{decl_name%}: missing leaf"
      | some raw => Tensor.ofRaw! (σ := σ) raw))
    template).run 0).1

/-- Differentiate an existing output with respect to every tensor leaf in one
native engine invocation. This does not accumulate parameter gradients. Saved
intermediates are released unless retained; omitted retention follows `createGraph`.
Unused leaves receive zero gradients. -/
def grad {σ : StaticSpec} [TensorStruct α]
    (output : Tensor σ) (inputs : α) (cotangent : Tensor σ)
    (retainGraph : Option Bool := none) (createGraph : Bool := false) : IO α := do
  let gradients ← RawTensor.gradMany output.raw (rawLeaves inputs) cotangent.raw
    (retainGraph.getD createGraph) createGraph
  let (result, count) ← ((mapM (m := StateT Nat IO) (fun {τ} _ => do
    let index ← get
    set (index + 1)
    match gradients[index]? with
    | none => throw (IO.userError "TensorStruct.grad: missing gradient leaf")
    | some raw =>
      pure (Tensor.ofRaw! (σ := τ) raw)) inputs).run 0)
  if count != gradients.size then
    throw (IO.userError "TensorStruct.grad: unexpected gradient leaves")
  pure result

/-- Pure first derivatives of a scalar-valued function over a tensor tree with
    floating leaves, the only dtypes that take gradients.
    Fresh differentiation variables live entirely inside the native callback;
    only detached gradients escape. Identical input values in different leaves
    remain independent variables. No parameter gradient buffers are mutated. -/
def functionalGrad {device : Device} [TensorStruct α] [FloatingTensorStruct α]
    (f : α → Tensor { shape := #[], dtype := .Float32, device })
    (inputs : α) : α :=
  withRawLeaves inputs (RawTensor.functionalGrad! (rawLeaves inputs)
    (fun leaves => (f (withRawLeaves inputs leaves)).raw))

/-- Apply a scalar multiplication to all tensors -/
def scale [FloatingTensorStruct α] (model : α) (s : Float) : α :=
  FloatingTensorStruct.map (fun t => Tensor.mulScalar t s) model

/-- Element-wise addition of two structures -/
def add [FloatingTensorStructZip α] (a b : α) : α :=
  FloatingTensorStruct.zipWith (fun lhs rhs => Tensor.add lhs rhs) a b

/-- Element-wise subtraction of two structures -/
def sub [FloatingTensorStructZip α] (a b : α) : α :=
  FloatingTensorStruct.zipWith (fun lhs rhs => Tensor.sub lhs rhs) a b

/-- Check if all tensors in the structure satisfy a predicate -/
def all [TensorStruct α] (p : ∀ {σ}, Tensor σ → Bool) (model : α) : Bool :=
  fold (fun t acc => acc && p t) true model

/-- Check if any tensor in the structure satisfies a predicate -/
def any [TensorStruct α] (p : ∀ {σ}, Tensor σ → Bool) (model : α) : Bool :=
  fold (fun t acc => acc || p t) false model

end TensorStruct

end Tyr
