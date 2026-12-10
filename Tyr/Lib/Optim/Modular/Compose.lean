/-
  Tyr/Lib/Optim/Modular/Compose.lean

  Composition rules for the modular norm.

  The modular norm is defined recursively via two operations:
  1. Sequential composition (M₂ ∘ M₁): layers applied in sequence
  2. Parallel concatenation (M₁, M₂): layers applied to different parts

  Key formulas from the paper:
  - Sequential: ||w||_{M₂∘M₁} = max(ν₂·||w₁||, ||w₂||)
  - Sequential: ν_{M₂∘M₁} = ν₁ · ν₂
  - Parallel: ||w|| = √(||w₁||² + ||w₂||²) for ℓ₂ combination
-/
import Tyr.Lib.Optim.Modular.Norm
import Tyr.Core.TensorStruct.Derive

namespace Tyr.Optim.Modular

open Tyr (TensorStruct)

/-! ## Product Types

Products represent either:
- Sequential composition: (M₁, M₂) where M₂ is applied after M₁
- Parallel composition: modules operating on different inputs

We provide a `Sequential` wrapper to distinguish composition semantics.
-/

/-- Marker for sequential composition: M₂ applied after M₁ -/
structure Sequential (M₁ M₂ : Type) where
  first : M₁
  second : M₂

/-- TensorStruct for Sequential just combines the two modules -/
instance [TensorStruct M₁] [TensorStruct M₂] : TensorStruct (Sequential M₁ M₂) where
  map f s := ⟨TensorStruct.map f s.first, TensorStruct.map f s.second⟩
  mapM f s := do
    let first' ← TensorStruct.mapM f s.first
    let second' ← TensorStruct.mapM f s.second
    pure ⟨first', second'⟩
  fold f init s :=
    let acc := TensorStruct.fold f init s.first
    TensorStruct.fold f acc s.second
  mapAtM f role path s := do
    let first' ← TensorStruct.mapAtM f role (path.push "first") s.first
    let second' ← TensorStruct.mapAtM f role (path.push "second") s.second
    pure ⟨first', second'⟩
  foldAt f role path init s :=
    let acc := TensorStruct.foldAt f role (path.push "first") init s.first
    TensorStruct.foldAt f role (path.push "second") acc s.second

derive_tensor_struct_for Sequential

/-! ## Sequential Composition

For M₂ ∘ M₁ (M₂ applied after M₁):

  ||w||_{M₂∘M₁} = max(ν₂ · ||w₁||_{M₁}, ||w₂||_{M₂})

This ensures that the "downstream" sensitivity ν₂ scales up the first layer's norm.

  ν_{M₂∘M₁} = ν₁ · ν₂  (sensitivities multiply)
  μ_{M₂∘M₁} = max(μ₁ · ν₂, μ₂)
-/

instance [NormedModule M₁] [NormedModule M₂] : NormedModule (Sequential M₁ M₂) where
  norm s :=
    let n₁ := NormedModule.norm s.first
    let n₂ := NormedModule.norm s.second
    let ν₂ := NormedModule.nu s.second
    max (ν₂ * n₁) n₂

  dualNorm s :=
    let d₁ := NormedModule.dualNorm s.first
    let d₂ := NormedModule.dualNorm s.second
    let ν₂ := NormedModule.nu s.second
    -- Dual of max is sum with scaling
    ν₂ * d₁ + d₂

  nu s := NormedModule.nu s.first * NormedModule.nu s.second

  mu s :=
    let μ₁ := NormedModule.mu s.first
    let μ₂ := NormedModule.mu s.second
    let ν₂ := NormedModule.nu s.second
    max (μ₁ * ν₂) μ₂

  normalize s :=
    -- Normalize both components to "saturate" the max
    ⟨NormedModule.normalize s.first, NormedModule.normalize s.second⟩

  normalizeDual s :=
    ⟨NormedModule.normalizeDual s.first, NormedModule.normalizeDual s.second⟩

/-! ## Parallel Composition (Product Types)

For parallel modules (M₁, M₂) operating on different inputs:

  ||(w₁, w₂)|| = √(||w₁||² + ||w₂||²)  (ℓ₂ combination)

This is appropriate when the outputs are concatenated or added.

For outputs that are separately processed:
  ||(w₁, w₂)|| = max(||w₁||, ||w₂||)  (ℓ∞ combination)
-/

/-- Parallel composition with ℓ₂ norm combination -/
instance [NormedModule M₁] [NormedModule M₂] : NormedModule (M₁ × M₂) where
  -- ℓ₂ combination of norms
  norm p :=
    let n₁ := NormedModule.norm p.1
    let n₂ := NormedModule.norm p.2
    Float.sqrt (n₁ * n₁ + n₂ * n₂)

  dualNorm p :=
    let d₁ := NormedModule.dualNorm p.1
    let d₂ := NormedModule.dualNorm p.2
    Float.sqrt (d₁ * d₁ + d₂ * d₂)

  -- For parallel, take max sensitivity
  nu p := max (NormedModule.nu p.1) (NormedModule.nu p.2)

  mu p :=
    let μ₁ := NormedModule.mu p.1
    let μ₂ := NormedModule.mu p.2
    Float.sqrt (μ₁ * μ₁ + μ₂ * μ₂)

  normalize p :=
    (NormedModule.normalize p.1, NormedModule.normalize p.2)

  normalizeDual p :=
    (NormedModule.normalizeDual p.1, NormedModule.normalizeDual p.2)

/-! ## Array and Vector Instances

For a homogeneous array of modules (like transformer blocks):
  ||[w₁, ..., wₙ]|| = max_i ||wᵢ|| · √n  (for sequential)
  ||[w₁, ..., wₙ]|| = √(Σᵢ ||wᵢ||²)    (for parallel)

We use ℓ₂ combination as the default for arrays.
-/

instance [NormedModule M] : NormedModule (Array M) where
  norm arr :=
    let norms := arr.map NormedModule.norm
    Float.sqrt (norms.foldl (fun acc n => acc + n * n) 0.0)

  dualNorm arr :=
    let duals := arr.map NormedModule.dualNorm
    Float.sqrt (duals.foldl (fun acc d => acc + d * d) 0.0)

  nu arr :=
    -- For sequential array, multiply sensitivities
    arr.foldl (fun acc m => acc * NormedModule.nu m) 1.0

  mu arr :=
    let mus := arr.map NormedModule.mu
    Float.sqrt (mus.foldl (fun acc μ => acc + μ * μ) 0.0)

  normalize arr := arr.map NormedModule.normalize

  normalizeDual arr := arr.map NormedModule.normalizeDual

instance [NormedModule M] {n : Nat} : NormedModule (Vector M n) where
  norm v :=
    let norms := v.toArray.map NormedModule.norm
    Float.sqrt (norms.foldl (fun acc n => acc + n * n) 0.0)

  dualNorm v :=
    let duals := v.toArray.map NormedModule.dualNorm
    Float.sqrt (duals.foldl (fun acc d => acc + d * d) 0.0)

  nu v :=
    v.toArray.foldl (fun acc m => acc * NormedModule.nu m) 1.0

  mu v :=
    let mus := v.toArray.map NormedModule.mu
    Float.sqrt (mus.foldl (fun acc μ => acc + μ * μ) 0.0)

  normalize v := v.map NormedModule.normalize

  normalizeDual v := v.map NormedModule.normalizeDual

end Tyr.Optim.Modular
