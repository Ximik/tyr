import LeanTest
import Tyr.Core.Torch

namespace Tests.TestResampleOwnership

/-- Build fresh boxed floats rather than relying on immortal literal arrays.
The input array has no owner left when this function returns. -/
@[noinline] private def freshPassthrough : IO (Float × Array Float) := do
  let tick ← IO.monoNanosNow
  let value := (tick % 100).toFloat
  let output := Tyr.Data.resampleSoxrHq #[value, value + 0.5, value + 1] 16000 16000
  pure (value, output)

@[test]
def testResamplePassthroughOwnsReturnedSamples : IO Unit := do
  for _ in [:10] do
    let (value, output) ← freshPassthrough
    -- Reuse recently freed Float allocations before observing the result.
    let allocations := (Array.range 1000).map fun n => n.toFloat * 1.25
    LeanTest.assertEqual allocations[999]! 1248.75
    LeanTest.assertEqual output #[value, value + 0.5, value + 1]

@[test]
def testResamplePassthroughPreservesArrayAliases : IO Unit := do
  let tick ← IO.monoNanosNow
  let value := (tick % 100).toFloat
  let source := #[value, value + 0.5]
  let output := Tyr.Data.resampleSoxrHq source 24000 24000
  let changed := output.set! 0 (value + 9)
  LeanTest.assertEqual changed #[value + 9, value + 0.5]
  LeanTest.assertEqual source #[value, value + 0.5]
  LeanTest.assertEqual (Tyr.Data.resampleSoxrHq #[] 16000 16000) #[]
  LeanTest.assertEqual (Tyr.Data.resampleSoxrHq #[] 16000 24000) #[]

@[test]
def testResampleValidAndBorrowedInputs : IO Unit := do
  let samples : Array Float := #[0.25, -0.5, 0.75, 0.0]
  let same := Tyr.Data.resampleSoxrHq samples 24000 24000
  LeanTest.assertEqual same samples
  LeanTest.assertEqual samples #[0.25, -0.5, 0.75, 0.0]
  LeanTest.assertEqual (Tyr.Data.resampleSoxrHq #[] 48000 24000) #[]
  let input := Array.replicate 16 (0.25 : Float)
  let output := Tyr.Data.resampleSoxrHq input 48000 24000
  LeanTest.assertEqual output.size 8
  LeanTest.assertTrue (output.all fun x => !x.isNaN && !x.isInf)
  LeanTest.assertEqual input (Array.replicate 16 (0.25 : Float))
  let fractional := Tyr.Data.resampleSoxrHq #[0.25, 0.25, 0.25] 2 3
  LeanTest.assertEqual fractional.size 5
  LeanTest.assertTrue (fractional.all fun x => !x.isNaN && !x.isInf)

end Tests.TestResampleOwnership
