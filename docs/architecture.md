# Architecture

Rules for library code under `Tyr/`. The first part says where code lives; `lake exe CheckLayers` checks it. The second part says what the type of an operation requires and how a call can end; of it, `CheckLayers` checks only that the library uses no panicking function, and the rest is held by review.

## Where code lives

### Layers
- `Tyr/Core` ← `Tyr/IO` ← `Tyr/Lib` ← `Tyr/Model`: a module imports only from its own layer or those to its left.
- Every module under `Tyr/` is in one of the four layers.
- `import Tyr` gives every module of `Tyr/Core`, `Tyr/IO` and `Tyr/Lib` outside `Tyr/Core/FFI/`, and no `Tyr/Model` module. A model is imported by its own module.
- `lake build Tyr` builds `Tyr.lean` and every `Tyr/Model` module (`globs` in `lakefile.lean`).

### Namespaces
- A constant declared in `Tyr/<layer>/<D>/…` or `Tyr/<layer>/<D>.lean` is named `Tyr.<D>.…`; in `Tyr/Core`, `Tyr.…`.
- Exception: a function in the namespace of a type declared in another module (`Tyr.Tensor.saveSafeTensor`, `Nat.ceilDiv`).

### FFI
- `@[extern]` only in `Tyr/Core/FFI/`.
- `Tyr/Core/FFI/` imports nothing else from `Tyr`.
- `!` operations only in `Tyr/Core/FFI/`.

### Shape
- Shape arithmetic only in `Tyr/Core/Shape/`.
- `Shape.foo` gives the result shape; its admission is a decidable `Shape.FooCompatible : … → Prop`.

## What an operation's type requires

### The inputs an operation admits

A typed operation admits exactly the inputs for which it has a meaning.

- What libtorch accepts or rejects is not an argument. If libtorch rejects a call that has a meaning, the operation gives that meaning itself; if libtorch accepts a call that has none, the type excludes it.
- What is known statically (shape, axis, size, dtype) is required by the type, so a violation is a type error and not a failure at run time.
- A requirement is there for the meaning of the operation, not for the convenience of its implementation: a case that has a result is not excluded because the code that produces it would be awkward.

### How a call ends

A call ends in a result or in one of three ways.

| The call | Ends in | Example |
| --- | --- | --- |
| does not satisfy the type | a type error | a concatenation of shapes that differ off the axis |
| has no result for these values | an error value from `foo?`, an `IO` error from an effectful operation | a singular matrix, a factorization that does not converge |
| has a result the runtime cannot produce | an abort with a report, in `foo` and in `foo?` | no kernel in the backend, a size that cannot be represented or allocated |

- An abort is never a bare signal.
- Tyr does not stand in for a missing kernel: it writes none of its own, does not compute in another dtype and cast back, and returns no placeholder.
- NaN and infinities are values, not failures: every operation propagates them, `foo?` included.
- A scalar that the operation converts to the tensor's dtype (a fill value, a clamp bound, an exponent) is converted by IEEE rounding; out of range gives ±inf.

How the native side tells these cases apart is in the chapter on the native side.

### No panic

The library uses no function that panics: no `xs[i]!`, `set!`, `toNat!`, `head!`, `panic!` and the like. An access carries its proof, or the function returns an error.

### Facts in types

A fact the library guarantees about a value it returns is in the value's type. Only values that come from outside are checked. A `?`, a `getD` or an error on data the library produced itself means a type in between lost a fact the code knew.

`Indices` is the pattern:

```lean
/-- Values in `Fin n`, laid out with shape `s` on `dev`. Built only by the
functions of this module, each of which guarantees the bound. -/
structure Indices (s : Shape) (n : Nat) (dev : Device) where
  private mk ::
  private storage : Tensor ⟨s, .Int64, dev⟩
```

The bound `n` is in the type and the constructor is private. Every value was built by a function that guarantees the bound:

- A function that produces values satisfies the bound by construction and checks nothing: `arange (n : Nat) : Indices #[n] n .CPU`.
- Data from outside is checked once, by a `?` function: `ofArray? (values : Array Nat) (n : Nat) : Except String (Indices #[values.size] n .CPU)`.
- An operation keeps the bound in its result type: `cat (a : Indices s1 n dev) (b : Indices s2 n dev) … : Indices (Shape.cat s1 s2 dim) n dev`.
- A consumer indexes without a check: `toFinArray (ix : Indices s n dev) : Array (Fin n)`.

The same holds for any other fact:

- a guaranteed length is a `Vector`;
- two tables that are always filled together are one table of records;
- an id that refers only to entries created before it carries that bound;
- a value read from outside (a token id from a tokenizer, a sample rate from a file) is checked where it enters and carried with its bound from there on.

### Changing a fact without rebuilding a container

When the fact sits in the element type of a container (`Array (Fin n)`), changing or exposing it would mean rebuilding the container. Proofs are erased and `Fin n` is represented by its `Nat`, so the representation stays the same. The conversion is written safely and implemented by a cast:

```lean
private unsafe def widenUnsafe (s : State pieces n) : State pieces (n + 1) :=
  unsafeCast s

@[implemented_by widenUnsafe]
private def widen (s : State pieces n) : State pieces (n + 1) where
  words := s.words.map (·.map Fin.castSucc)
  …
```

The safe body states what the function means. The cast is correct only when no code can tell its result from the safe body's:

- both types share their runtime representation;
- every function that reads the result gives the same answer on both.

Hashing and comparison of a `Fin n` read only its value, so they agree. What depends on how a value was built does not have to: a hash table rebuilt by insertion may enumerate its entries in another order than the one the cast keeps, so code that reads that order tells the two apart.

A safe body is preferred to `opaque`, which leaves the result unknown to the logic.
