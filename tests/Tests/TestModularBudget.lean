import LeanTest
import Tyr.Lib.Optim.Modular.Budget

open LeanTest
open Tyr.Optim.Modular

/-! Tests for modular LR budget compilation. -/

structure MockLayer where
  nuVal : Float
  muVal : Float
  deriving Repr, BEq

instance : Tyr.TensorStruct MockLayer where
  map _ x := x
  mapM _ x := pure x
  fold _ init _ := init
  mapAtM _ _ _ x := pure x
  foldAt _ _ _ init _ := init

instance : NormedModule MockLayer where
  norm m := pure (Float.abs m.muVal)
  dualNorm m := pure (Float.abs m.muVal)
  nu m := pure m.nuVal
  mu m := pure m.muVal
  normalize m := pure m
  normalizeDual m := m

@[test]
def testSequentialDownstreamScalesNonEmpty : IO Unit := do
  let cfg : BudgetConfig := {}
  let layers : Array MockLayer := #[
    { nuVal := 1.2, muVal := 0.8 },
    { nuVal := 1.1, muVal := 0.6 },
    { nuVal := 0.9, muVal := 0.7 }
  ]
  let scales ← IO.ofExcept (sequentialDownstreamScales cfg layers)
  LeanTest.assertTrue (scales.size == layers.size && decide (scales.size > 0))
    s!"Expected non-empty scales with matching size, got {scales.size}"

@[test]
def testSequentialDownstreamScalesPositiveFinite : IO Unit := do
  let cfg : BudgetConfig := {
    minMultiplier := 1e-4
    maxMultiplier := 1e2
    globalScale := 0.5
  }
  let layers : Array MockLayer := #[
    { nuVal := 10.0, muVal := 0.2 },
    { nuVal := 0.3, muVal := 5.0 },
    { nuVal := 2.5, muVal := 1.7 }
  ]
  let scales ← IO.ofExcept (sequentialDownstreamScales cfg layers)
  LeanTest.assertTrue (decide (scales.size > 0)) "Expected at least one compiled scale"
  for s in scales do
    LeanTest.assertTrue (decide (s > 0.0)) s!"Scale should be positive, got {s}"
    LeanTest.assertTrue (Float.isFinite s) s!"Scale should be finite, got {s}"

@[test]
def testBudgetMultiplierMonotonicWithSensitivity : IO Unit := do
  let cfg : BudgetConfig := {}
  let lowSens : Array MockLayer := #[{ nuVal := 1.0, muVal := 0.5 }]
  let highSens : Array MockLayer := #[{ nuVal := 1.0, muVal := 2.0 }]
  let lowMul := (← IO.ofExcept (sequentialDownstreamScales cfg lowSens)).foldl (fun _ s => s) 0.0
  let highMul := (← IO.ofExcept (sequentialDownstreamScales cfg highSens)).foldl (fun _ s => s) 0.0
  LeanTest.assertTrue (decide (lowMul > highMul))
    s!"Expected lower sensitivity to get higher multiplier, got {lowMul} vs {highMul}"
