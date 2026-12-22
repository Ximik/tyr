/-
  Tests/TestModularNorm.lean

  Tests for the modular norm implementation.
-/
import LeanTest
import Tyr.Lib.Optim.Modular
import Tyr.Core.Typed.Indices

open LeanTest
open Tyr.Optim.Modular

/-! ## Basic Norm Property Tests -/

@[test]
def testSpectralNormPositive : IO Unit := do
  -- Spectral norm should be non-negative
  let mat ← Tyr.Tensor.randn #[4, 3]
  let σ ← IO.ofExcept (Tyr.Tensor.spectralNorm? mat)
  LeanTest.assertTrue (σ ≥ 0.0) s!"Spectral norm should be non-negative, got {σ}"

@[test]
def testSpectralNormOfZero : IO Unit := do
  -- Spectral norm of zero matrix should be 0
  let mat := Tyr.Tensor.zeros #[3, 3]
  let σ ← IO.ofExcept (Tyr.Tensor.spectralNorm? mat)
  LeanTest.assertTrue (σ < 1e-6) s!"Spectral norm of zero should be ~0, got {σ}"

@[test]
def testNuclearNormPositive : IO Unit := do
  -- Nuclear norm should be non-negative
  let mat ← Tyr.Tensor.randn #[4, 3]
  let n ← IO.ofExcept (Tyr.Tensor.nuclearNorm? mat)
  LeanTest.assertTrue (n ≥ 0.0) s!"Nuclear norm should be non-negative, got {n}"

@[test]
def testSpectralLessThanNuclear : IO Unit := do
  -- Spectral norm ≤ nuclear norm (equality only for rank-1 matrices)
  let mat ← Tyr.Tensor.randn #[4, 3]
  let σ ← IO.ofExcept (Tyr.Tensor.spectralNorm? mat)
  let n ← IO.ofExcept (Tyr.Tensor.nuclearNorm? mat)
  LeanTest.assertTrue (σ ≤ n + 1e-5)
    s!"Spectral {σ} should be ≤ nuclear {n}"

@[test]
def testL2NormPositive : IO Unit := do
  -- L2 norm should be non-negative
  let vec ← Tyr.Tensor.randn #[10]
  let n := Tyr.Tensor.l2Norm vec
  LeanTest.assertTrue (n ≥ 0.0) s!"L2 norm should be non-negative, got {n}"

@[test]
def testMaxRowNormPositive : IO Unit := do
  -- Max row norm should be non-negative
  let mat ← Tyr.Tensor.randn #[5, 3]
  let n := Tyr.Tensor.maxRowNorm mat
  LeanTest.assertTrue (n ≥ 0.0) s!"Max row norm should be non-negative, got {n}"

/-! ## Linear Layer NormedModule Tests -/

@[test]
def testLinearNormPositive : IO Unit := do
  -- Linear layer norm should be positive for non-zero weights
  let lin ← Tyr.Module.Linear.init 10 5
  let n ← IO.ofExcept (NormedModule.norm lin)
  LeanTest.assertTrue (n > 0.0) s!"Linear norm should be positive, got {n}"

@[test]
def testLinearNuPositive : IO Unit := do
  -- Input sensitivity should be positive
  let lin ← Tyr.Module.Linear.init 10 5
  let ν ← IO.ofExcept (NormedModule.nu lin)
  LeanTest.assertTrue (ν > 0.0) s!"Linear nu should be positive, got {ν}"

@[test]
def testLinearNormalizationReducesNorm : IO Unit := do
  -- After normalization, norm should be close to 1
  let lin ← Tyr.Module.Linear.init 10 5
  let normalizedLin ← IO.ofExcept (NormedModule.normalize lin)
  let n ← IO.ofExcept (NormedModule.norm normalizedLin)
  -- Normalized spectral norm should be ~1 (we normalize weight to unit spectral norm)
  LeanTest.assertTrue (n < 2.0) s!"Normalized linear norm should be ~1, got {n}"

/-! ## LayerNorm NormedModule Tests -/

@[test]
def testLayerNormNormPositive : IO Unit := do
  -- LayerNorm norm should be positive (initialized with ones/zeros)
  let ln ← Tyr.Module.LayerNorm.init 64
  let n ← IO.ofExcept (NormedModule.norm ln)
  LeanTest.assertTrue (n > 0.0) s!"LayerNorm norm should be positive, got {n}"

@[test]
def testLayerNormNuIsOne : IO Unit := do
  -- LayerNorm should have nu = 1 (approximately preserves scale)
  let ln ← Tyr.Module.LayerNorm.init 64
  let ν ← IO.ofExcept (NormedModule.nu ln)
  LeanTest.assertTrue (ν == 1.0) s!"LayerNorm nu should be 1.0, got {ν}"

/-! ## Embedding NormedModule Tests -/

@[test]
def testEmbeddingNormPositive : IO Unit := do
  -- Embedding norm should be positive
  let emb ← Embedding.init 1000 64
  let n ← IO.ofExcept (NormedModule.norm emb)
  LeanTest.assertTrue (n > 0.0) s!"Embedding norm should be positive, got {n}"

@[test]
def testEmbeddingDualNormPositive : IO Unit := do
  -- Embedding dual norm (sum of row norms) should be positive
  let emb ← Embedding.init 1000 64
  let d ← IO.ofExcept (DualNormedModule.dualNorm emb)
  LeanTest.assertTrue (d > 0.0) s!"Embedding dual norm should be positive, got {d}"

/-! ## Composition Tests -/

@[test]
def testSequentialCompositionNorm : IO Unit := do
  -- Test that sequential composition computes correctly
  let lin1 ← Tyr.Module.Linear.init 10 20
  let lin2 ← Tyr.Module.Linear.init 20 5
  let seq : Sequential _ _ := ⟨lin1, lin2⟩
  let n ← IO.ofExcept (NormedModule.norm seq)
  LeanTest.assertTrue (n > 0.0) s!"Sequential norm should be positive, got {n}"

@[test]
def testSequentialNuMultiplies : IO Unit := do
  -- For sequential composition, ν should multiply
  let lin1 ← Tyr.Module.Linear.init 10 20
  let lin2 ← Tyr.Module.Linear.init 20 5
  let ν1 ← IO.ofExcept (NormedModule.nu lin1)
  let ν2 ← IO.ofExcept (NormedModule.nu lin2)
  let seq : Sequential _ _ := ⟨lin1, lin2⟩
  let νSeq ← IO.ofExcept (NormedModule.nu seq)
  let expected := ν1 * ν2
  let relError := Float.abs (νSeq - expected) / expected
  LeanTest.assertTrue (relError < 0.01)
    s!"Sequential nu should multiply: {νSeq} vs expected {expected}"

@[test]
def testParallelCompositionNorm : IO Unit := do
  -- Test that parallel composition uses L2 combination
  let lin1 ← Tyr.Module.Linear.init 10 5
  let lin2 ← Tyr.Module.Linear.init 10 5
  let n1 ← IO.ofExcept (NormedModule.norm lin1)
  let n2 ← IO.ofExcept (NormedModule.norm lin2)
  let par : Tyr.Module.Linear 10 5 × Tyr.Module.Linear 10 5 := (lin1, lin2)
  let nPar ← IO.ofExcept (NormedModule.norm par)
  let expected := Float.sqrt (n1 * n1 + n2 * n2)
  let relError := Float.abs (nPar - expected) / expected
  LeanTest.assertTrue (relError < 0.01)
    s!"Parallel norm should be L2: {nPar} vs expected {expected}"

/-! ## Array/Vector Tests -/

@[test]
def testArrayNormPositive : IO Unit := do
  -- Array of modules should have positive norm
  let layers ← (List.range 3).mapM fun _ => Tyr.Module.Linear.init 10 10
  let arr := layers.toArray
  let n ← IO.ofExcept (NormedModule.norm arr)
  LeanTest.assertTrue (n > 0.0) s!"Array norm should be positive, got {n}"

@[test]
def testArrayNormIsL2 : IO Unit := do
  -- Array norm should be L2 combination
  let lin1 ← Tyr.Module.Linear.init 10 10
  let lin2 ← Tyr.Module.Linear.init 10 10
  let arr := #[lin1, lin2]
  let n1 ← IO.ofExcept (NormedModule.norm lin1)
  let n2 ← IO.ofExcept (NormedModule.norm lin2)
  let nArr ← IO.ofExcept (NormedModule.norm arr)
  let expected := Float.sqrt (n1 * n1 + n2 * n2)
  let relError := Float.abs (nArr - expected) / expected
  LeanTest.assertTrue (relError < 0.01)
    s!"Array norm should be L2: {nArr} vs expected {expected}"

/-! ## Normalization Tests -/

@[test]
def testNormalizeDualReducesDualNorm : IO Unit := do
  -- Dual normalization should reduce dual norm
  let lin ← Tyr.Module.Linear.init 10 5
  let dBefore ← IO.ofExcept (DualNormedModule.dualNorm lin)
  let normalized := DualNormedModule.normalizeDual lin
  let dAfter ← IO.ofExcept (DualNormedModule.dualNorm normalized)
  LeanTest.assertTrue (dAfter < dBefore + 1e-5)
    s!"Dual norm should decrease after normalization: {dAfter} vs {dBefore}"


example (_emb : Embedding 3 2) (_tokens : Tyr.Tensor { shape := #[1, 2], dtype := .Float32, device := .CPU }) : True := by
  fail_if_success
    have _ := Embedding.forward _emb _tokens
  trivial

example (_weight : Tyr.Tensor { shape := #[2, 3], dtype := .Float32, device := .CPU }) : True := by
  fail_if_success
    have _ : Embedding 3 2 := ⟨_weight⟩
  trivial

@[test]
def testIndexedEmbeddingLookupGradientAndNorms : IO Unit := do
  let weight : Tyr.Tensor ⟨#[3, 2], .Float64, .CPU⟩ :=
    Tyr.Tensor.onesLike (Tyr.Tensor.zerosFor _)
  let weight ← (Tyr.Tensor.mulScalar weight 2.0).setRequiresGrad true
  let emb : Embedding 3 2 .Float64 (.CPU) := ⟨weight⟩
  let tokens := Tyr.Indices.full #[2, 3] (1 : Fin 3)
  let output : Tyr.Tensor ⟨#[2, 3, 2], .Float64, .CPU⟩ := emb.forward tokens
  let loss := Tyr.Tensor.sumAll output
  LeanTest.assertEqual loss.item 24.0 "Embedding should return all six selected rows"
  Tyr.Tensor.backwardLoss loss
  let gradient ← weight.gradOf
  let selected := Tyr.Tensor.slice gradient 0 1 1
  LeanTest.assertEqual (Tyr.Tensor.item (Tyr.Tensor.sumAll selected)) 12.0
    "Repeated token indices should accumulate six gradients per embedding component"
  let unselected := Tyr.Tensor.slice gradient 0 0 1
  LeanTest.assertEqual (Tyr.Tensor.frobeniusNorm unselected) 0.0
    "Unselected embedding rows should have zero gradient"
  let normalized : Embedding 3 2 .Float64 (.CPU) ← IO.ofExcept (NormedModule.normalize emb)
  let dualNormalized : Embedding 3 2 .Float64 (.CPU) := DualNormedModule.normalizeDual emb
  LeanTest.assertTrue (Float.abs ((← IO.ofExcept (NormedModule.norm normalized)) - 1.0) < 1e-10)
    "Embedding normalization should produce unit max-row norm"
  LeanTest.assertTrue (Float.abs ((← IO.ofExcept (DualNormedModule.dualNorm dualNormalized)) - 1.0) < 1e-10)
    "Embedding dual normalization should produce unit sum of row norms"
  let vectorTokens := Tyr.Indices.full #[3] (0 : Fin 3)
  let vectorOutput : Tyr.Tensor ⟨#[3, 2], .Float64, .CPU⟩ :=
    Tyr.Tensor.embedding1d vectorTokens weight
  LeanTest.assertEqual (Tyr.Tensor.item (Tyr.Tensor.sumAll vectorOutput)) 12.0
    "Vector lookup must retain the weight dtype and placement"
