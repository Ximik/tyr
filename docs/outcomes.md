# Outcomes of an operation

What a call can end in: a type error, an error value, or an abort with a report.

- A typed operation admits exactly the inputs for which it has a meaning. What libtorch accepts or rejects is not an argument.
- What is known statically (shape, axis, size, dtype) is required by the type.
- `foo?` returns an error only when the operation has no result for these values (a singular matrix, a factorization that does not converge). Effectful operations return it as an `IO` error.
- A result that exists but that the runtime cannot produce (no kernel in the backend, a size that cannot be represented or allocated) aborts with a report, in `foo` and in `foo?`. Never a bare signal. Tyr does not stand in for a missing kernel: it writes none of its own, does not compute in another dtype and cast back, and returns no placeholder.
- NaN and infinities are values: every operation propagates them, `foo?` included.
- A scalar that the operation converts to the tensor's dtype (a fill value, a clamp bound, an exponent) is converted by IEEE rounding; out of range gives ±inf.
- No Lean panic: no `xs[i]!`, `set!`, `toNat!`, `head!`, `panic!` etc. in the library. An access carries its proof, or the function returns an error.
- A fact the library guarantees about a value it returns is in the value's type. Only values that come from outside are checked: a `?`, a `getD` or an error on data the library produced itself means a type in between lost a fact the code knew.

## Facts in types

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

The same holds for any other fact: a guaranteed length is a `Vector`, two tables that are always filled together are one table, ids that refer only to entries created before them carry that bound.

When the fact sits in the element type of a container (`Array (Fin n)`), changing or exposing it would mean rebuilding the container. Proofs are erased and `Fin n` is represented by its `Nat`, so the representation stays the same. The conversion is written safely and implemented by a cast:

```lean
private unsafe def widenUnsafe (s : State pieces n) : State pieces (n + 1) :=
  unsafeCast s

@[implemented_by widenUnsafe]
private def widen (s : State pieces n) : State pieces (n + 1) where
  words := s.words.map (·.map Fin.castSucc)
  …
```

The safe body states what the function means. The cast is correct only when both types share their runtime representation and everything that reads the values (hashing, comparison) sees the same data. A safe body is preferred to `opaque`, which leaves the result unknown to the logic.
