# Outcomes of an operation

What a call can end in: a type error, an error value, or an abort with a report.

- A typed operation admits exactly the inputs for which it has a meaning. What libtorch accepts or rejects is not an argument.
- What is known statically (shape, axis, size, dtype) is required by the type.
- `foo?` returns an error only when the operation has no result for these values (a singular matrix, a factorization that does not converge). Effectful operations return it as an `IO` error.
- A result that exists but that the runtime cannot produce (no kernel in the backend, a size that cannot be represented or allocated) aborts with a report, in `foo` and in `foo?`. Never a bare signal. Tyr does not stand in for a missing kernel: it writes none of its own, does not compute in another dtype and cast back, and returns no placeholder.
- NaN and infinities are values: every operation propagates them, `foo?` included.
- A scalar that the operation converts to the tensor's dtype (a fill value, a clamp bound, an exponent) is converted by IEEE rounding; out of range gives ±inf.
- No Lean panic: no `xs[i]!`, `set!`, `toNat!`, `head!`, `panic!` etc. in the library. An access carries its proof, or the function returns an error.
