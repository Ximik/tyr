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
  deriving TensorStruct


/-! ## Sequential Composition

For M₂ ∘ M₁ (M₂ applied after M₁):

  ||w||_{M₂∘M₁} = max(ν₂ · ||w₁||_{M₁}, ||w₂||_{M₂})

This ensures that the "downstream" sensitivity ν₂ scales up the first layer's norm.

  ν_{M₂∘M₁} = ν₁ · ν₂  (sensitivities multiply)
  μ_{M₂∘M₁} = max(μ₁ · ν₂, μ₂)
-/

instance [NormedModule M₁] [NormedModule M₂] : NormedModule (Sequential M₁ M₂) where
  norm s := do
    let n₁ ← NormedModule.norm s.first
    let n₂ ← NormedModule.norm s.second
    let ν₂ ← NormedModule.nu s.second
    pure (max (ν₂ * n₁) n₂)

  nu s := do pure ((← NormedModule.nu s.first) * (← NormedModule.nu s.second))

  mu s := do
    let μ₁ ← NormedModule.mu s.first
    let μ₂ ← NormedModule.mu s.second
    let ν₂ ← NormedModule.nu s.second
    pure (max (μ₁ * ν₂) μ₂)

  normalize s := do
    -- Normalize both components to "saturate" the max
    pure ⟨← NormedModule.normalize s.first, ← NormedModule.normalize s.second⟩

instance [DualNormedModule M₁] [DualNormedModule M₂] : DualNormedModule (Sequential M₁ M₂) where
  dualNorm s := do
    let d₁ ← DualNormedModule.dualNorm s.first
    let d₂ ← DualNormedModule.dualNorm s.second
    let ν₂ ← NormedModule.nu s.second
    -- Dual of max is sum with scaling
    pure (ν₂ * d₁ + d₂)

  normalizeDual s :=
    ⟨DualNormedModule.normalizeDual s.first, DualNormedModule.normalizeDual s.second⟩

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
  norm p := do
    let n₁ ← NormedModule.norm p.1
    let n₂ ← NormedModule.norm p.2
    pure (Float.sqrt (n₁ * n₁ + n₂ * n₂))

  -- For parallel, take max sensitivity
  nu p := do pure (max (← NormedModule.nu p.1) (← NormedModule.nu p.2))

  mu p := do
    let μ₁ ← NormedModule.mu p.1
    let μ₂ ← NormedModule.mu p.2
    pure (Float.sqrt (μ₁ * μ₁ + μ₂ * μ₂))

  normalize p := do
    pure (← NormedModule.normalize p.1, ← NormedModule.normalize p.2)

instance [DualNormedModule M₁] [DualNormedModule M₂] : DualNormedModule (M₁ × M₂) where
  dualNorm p := do
    let d₁ ← DualNormedModule.dualNorm p.1
    let d₂ ← DualNormedModule.dualNorm p.2
    pure (Float.sqrt (d₁ * d₁ + d₂ * d₂))

  normalizeDual p :=
    (DualNormedModule.normalizeDual p.1, DualNormedModule.normalizeDual p.2)

/-! ## Array and Vector Instances

For a homogeneous array of modules (like transformer blocks):
  ||[w₁, ..., wₙ]|| = max_i ||wᵢ|| · √n  (for sequential)
  ||[w₁, ..., wₙ]|| = √(Σᵢ ||wᵢ||²)    (for parallel)

We use ℓ₂ combination as the default for arrays.
-/

instance [NormedModule M] : NormedModule (Array M) where
  norm arr := do
    let norms ← arr.mapM NormedModule.norm
    pure (Float.sqrt (norms.foldl (fun acc n => acc + n * n) 0.0))

  nu arr :=
    -- For sequential array, multiply sensitivities
    arr.foldlM (fun acc m => do pure (acc * (← NormedModule.nu m))) 1.0

  mu arr := do
    let mus ← arr.mapM NormedModule.mu
    pure (Float.sqrt (mus.foldl (fun acc μ => acc + μ * μ) 0.0))

  normalize arr := arr.mapM NormedModule.normalize

instance [DualNormedModule M] : DualNormedModule (Array M) where
  dualNorm arr := do
    let duals ← arr.mapM DualNormedModule.dualNorm
    pure (Float.sqrt (duals.foldl (fun acc d => acc + d * d) 0.0))

  normalizeDual arr := arr.map DualNormedModule.normalizeDual

instance [NormedModule M] {n : Nat} : NormedModule (Vector M n) where
  norm v := do
    let norms ← v.toArray.mapM NormedModule.norm
    pure (Float.sqrt (norms.foldl (fun acc n => acc + n * n) 0.0))

  nu v :=
    v.toArray.foldlM (fun acc m => do pure (acc * (← NormedModule.nu m))) 1.0

  mu v := do
    let mus ← v.toArray.mapM NormedModule.mu
    pure (Float.sqrt (mus.foldl (fun acc μ => acc + μ * μ) 0.0))

  normalize v := v.mapM NormedModule.normalize

instance [DualNormedModule M] {n : Nat} : DualNormedModule (Vector M n) where
  dualNorm v := do
    let duals ← v.toArray.mapM DualNormedModule.dualNorm
    pure (Float.sqrt (duals.foldl (fun acc d => acc + d * d) 0.0))

  normalizeDual v := v.map DualNormedModule.normalizeDual

end Tyr.Optim.Modular
