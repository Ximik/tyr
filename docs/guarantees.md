# Guarantees

What an operation's type guarantees and where each condition is checked. `lake exe CheckLayers` checks the ban on panicking functions and that only `Tyr/Core/` and `Tyr/IO/` call the `!` operations; the rest is held by review.

## Meaning
- A type admits exactly the inputs with a meaningful result. What libtorch accepts or rejects is not an argument.
- A requirement serves the meaning of the operation, not the convenience of its implementation.
- NaN and ±inf are values: propagated, never failures. Exception: a cast to an integer type gives a platform-dependent integer for NaN, ±inf and a value outside the type's range.
- A scalar converted to a floating element type (fill value, clamp bound, exponent) is IEEE-rounded; out of range gives ±inf.
- No stand-in for a missing kernel: no kernel of our own, no computing in another dtype and casting back, no placeholder.

## Where a condition is checked
Once, where it becomes known; after that the fact lives in the value's type.

| Known | Checked by | Violation |
| --- | --- | --- |
| before the run: shape, axis, dtype, size | the type | compile error |
| on entry from outside: config, file, tokenizer | the entry point | error at entry |
| from computed values: singular matrix, factorization that does not converge | `foo?` | error value |
| never: no kernel, out of memory, a vector longer than the machine can address, a bug in tyr | — | abort with a report, never a bare signal |

- An operation that is in `IO` for its effect reports a failure from computed values as its `IO` error, not as a second error value.

## Facts in types
A fact the code knows about a value is stated in the value's type.
- A producer states in its result type what it guarantees; a consumer requires in its parameter types what it needs. Neither checks again.
- Two ways to state a fact:
  - the value carries its proof: `Fin n` (a number below `n`), `Vector α n` (an array of length `n`), a structure with a proof field;
  - an abstract type whose private constructor lets only its module create values, each keeping the invariant: `Indices s n dev` (indices below `n`).
- A check exists only where the fact first becomes known: where outside data enters, or in `foo?` on a computed value.
- A check or a fallback value for a case that cannot occur means the fact was dropped on the way; carry it instead.
- Where carrying it is unrealistic, the case aborts with `invariantFailure!`: the fact depends on what a native operation returns, or on a structure built at run time, such as a checkpoint plan whose shape the file decides.
- No function that crashes when its precondition fails (`xs[i]!`, `head!`, `panic!`, …): an access carries its proof or returns an error.
- The `!` operations of `Tyr/Core/FFI/` are untyped and abort on a bad argument. A typed operation calls one only with what its own type has established, so such an abort is a bug in tyr, never a caller's error.

## Changing a fact without copying
Converting a container to a type with a different fact (`Array (Fin n)` to `Array (Fin (n + 1))`) runs as `unsafeCast` instead of a copy: proofs do not exist at run time. Correct only when no code can tell the cast from the copy: the memory layout is the same, and where the copy would arrange its contents differently (a hash table rebuilt by insertion may iterate in another order), the value is private to its module and nothing there depends on the arrangement.

- **A fact Lean proves** (`State.widen` in the BPE trainer): a real definition, run as the cast through `@[implemented_by]`. Lean does not compare the two: the definition states what the cast must equal, and review holds that it does.
- **A fact kept by a private constructor** (`Indices.toFinArray`): `opaque`, run as the cast. A definition would need a fallback for a value not below `n`, which is a default the rules forbid. Lean knows only the type, so facts such as the result's length are checked at run time.
