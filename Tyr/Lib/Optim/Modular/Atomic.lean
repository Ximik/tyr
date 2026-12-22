/-
  Tyr/Lib/Optim/Modular/Atomic.lean

  NormedModule instances for atomic (leaf) neural network modules.

  Atomic modules are those whose norms are directly defined, not composed:
  - Linear: spectral norm (largest singular value)
  - LayerNorm: ℓ₂ norm of weight and bias
  - Embedding: max row norm

  These form the base cases for the recursive modular norm.
-/
import Tyr.Lib.Optim.Modular.Norm
import Tyr.Lib.Module.Linear
import Tyr.Lib.Module.LayerNorm
import Tyr.Core.Typed.Indices

namespace Tyr.Optim.Modular

open Tyr

/-! ## Linear Layer

For a linear layer y = Wx, the modular norm is the spectral norm:
  ||W||_σ = σ_max(W)

The dual norm (for gradients) is the nuclear norm:
  ||G||_* = Σ σᵢ(G)

Input sensitivity ν = ||W||_σ since ||Wx||₂ ≤ ||W||_σ ||x||₂.
-/

instance (in_dim out_dim : Nat) [NeZero in_dim] [NeZero out_dim] {d : DType} {dev : Device}
    [DType.FloatingOrComplex d] : DualNormedModule (Tyr.Module.Linear in_dim out_dim d dev) where
  norm m := do
    let weightNorm ← Tensor.spectralNorm? m.weight
    pure <| match m.bias with
      | some b => max weightNorm (Tensor.l2Norm b)
      | none => weightNorm

  dualNorm m := do
    let weightDual ← Tensor.nuclearNorm? m.weight
    pure <| match m.bias with
      | some b => weightDual + Tensor.l2Norm b
      | none => weightDual

  nu m := Tensor.spectralNorm? m.weight

  mu _ := pure 1.0  -- For well-normed modules

  normalize m := do
    let σ ← Tensor.spectralNorm? m.weight
    if σ == 0.0 then return m
    let normalizedWeight := Tensor.mulScalar m.weight (1.0 / σ)
    pure <| match m.bias with
      | some b =>
        let bNorm := Tensor.l2Norm b
        let normalizedBias := if bNorm == 0.0 then b else Tensor.mulScalar b (1.0 / bNorm)
        { m with weight := normalizedWeight, bias := some normalizedBias }
      | none => { m with weight := normalizedWeight }

  normalizeDual m :=
    -- For spectral norm, the dual normalization involves SVD projection
    -- For now, use Frobenius normalization as an approximation
    let fNorm := Tensor.frobeniusNorm m.weight
    if fNorm == 0.0 then m else
    let normalizedWeight := Tensor.mulScalar m.weight (1.0 / fNorm)
    match m.bias with
    | some b =>
      let bNorm := Tensor.l2Norm b
      let normalizedBias := if bNorm == 0.0 then b else Tensor.mulScalar b (1.0 / bNorm)
      { m with weight := normalizedWeight, bias := some normalizedBias }
    | none => { m with weight := normalizedWeight }

/-! ## LayerNorm

LayerNorm has learnable scale (weight) and shift (bias) parameters.
The modular norm combines them via ℓ₂:
  ||(γ, β)||_M = √(||γ||₂² + ||β||₂²)

Input sensitivity ν depends on the activation range, typically O(1).
-/

instance (dim : Nat) {d : DType} {dev : Device} [DType.FloatingOrComplex d] :
    DualNormedModule (Tyr.Module.LayerNorm dim d dev) where
  norm m :=
    let wNorm := Tensor.l2Norm m.weight
    let bNorm := Tensor.l2Norm m.bias
    pure (Float.sqrt (wNorm * wNorm + bNorm * bNorm))

  dualNorm m :=
    -- Dual of ℓ₂ is ℓ₂
    let wNorm := Tensor.l2Norm m.weight
    let bNorm := Tensor.l2Norm m.bias
    pure (Float.sqrt (wNorm * wNorm + bNorm * bNorm))

  nu _ := pure 1.0  -- LayerNorm approximately preserves scale

  mu _ := pure 1.0

  normalize m :=
    -- Compute norm inline to avoid recursion
    let wNorm := Tensor.l2Norm m.weight
    let bNorm := Tensor.l2Norm m.bias
    let n := Float.sqrt (wNorm * wNorm + bNorm * bNorm)
    pure <| if n == 0.0 then m else
    { m with
      weight := Tensor.mulScalar m.weight (1.0 / n)
      bias := Tensor.mulScalar m.bias (1.0 / n) }

  normalizeDual m :=
    -- Compute dual norm inline
    let wNorm := Tensor.l2Norm m.weight
    let bNorm := Tensor.l2Norm m.bias
    let n := Float.sqrt (wNorm * wNorm + bNorm * bNorm)
    if n == 0.0 then m else
    { m with
      weight := Tensor.mulScalar m.weight (1.0 / n)
      bias := Tensor.mulScalar m.bias (1.0 / n) }

/-! ## Embedding Layer

For an embedding table E ∈ ℝ^{V×d}, the modular norm is the max row norm:
  ||E||_M = max_i ||e_i||₂

This ensures that no single embedding vector dominates.
The dual norm is the sum of row norms (ℓ₁ of row ℓ₂ norms).
-/

/-- Embedding table: maps discrete tokens to continuous vectors -/
structure Embedding (vocabSize dim : Nat) (dtype : Tyr.DType := .Float32)
    (device : Tyr.Device := .CPU) where
  weight : Tyr.Tensor ⟨#[vocabSize, dim], dtype, device⟩
  deriving Tyr.TensorStruct

variable {dtype : Tyr.DType} {device : Tyr.Device}

namespace Embedding

/-- Initialize with small random values -/
def init (vocabSize dim : Nat) : IO (Embedding vocabSize dim) := do
  let std := 1.0 / Float.sqrt dim.toFloat
  let w ← Tyr.Tensor.randn #[vocabSize, dim]
  let weight := Tyr.Tensor.mulScalar w std
  let weight ← Tyr.Tensor.parameter weight
  pure { weight }

/-- Lookup embeddings for a batch of token indices -/
def forward {vocabSize dim batch seq : Nat}
    (emb : Embedding vocabSize dim dtype device)
    (indices : Tyr.Indices #[batch, seq] vocabSize device) : Tyr.Tensor ⟨#[batch, seq, dim], dtype, device⟩ :=
  Tyr.Tensor.embedding indices emb.weight

end Embedding

instance (vocabSize dim : Nat) [NeZero vocabSize] [DType.FloatingOrComplex dtype] :
    DualNormedModule (Embedding vocabSize dim dtype device) where
  norm m := pure (Tyr.Tensor.maxRowNorm m.weight)

  dualNorm m :=
    -- Sum of row norms
    let norms := Tyr.Tensor.rowNorms m.weight
    pure (Tyr.Tensor.item (Tyr.Tensor.sumAll norms))

  nu m := pure (Tyr.Tensor.maxRowNorm m.weight)

  mu _ := pure 1.0

  normalize m :=
    let n := Tyr.Tensor.maxRowNorm m.weight
    pure <| if n == 0.0 then m else
    { weight := Tyr.Tensor.mulScalar m.weight (1.0 / n) }

  normalizeDual m :=
    -- Compute dual norm inline to avoid recursion
    let norms := Tyr.Tensor.rowNorms m.weight
    let n := Tyr.Tensor.item (Tyr.Tensor.sumAll norms)
    if n == 0.0 then m else
    { weight := Tyr.Tensor.mulScalar m.weight (1.0 / n) }

end Tyr.Optim.Modular
