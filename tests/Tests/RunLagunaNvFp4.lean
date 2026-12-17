/-
  Tests/RunLagunaNvFp4.lean

  Validates NVFP4 dequantization (Tyr.Core.Quantization.NVFP4) against PyTorch
  ground truth in tests/Tests/fixtures/laguna/nvfp4.safetensors, on CPU and CUDA.

  This also exercises U8 and F8_E4M3 SafeTensors FFI loading, which the real
  Laguna-S-2.1-NVFP4 checkpoint depends on.

  Ground truth generator: tests/Tests/fixtures/laguna/gen_nvfp4_fixtures.py
-/
import Tyr.Core.Torch
import Tyr.Lib.Checkpoint.Plan
import Tyr.Core.Quantization.NVFP4

open Tyr.Quantization

open Tyr

variable {device : Device}

private def check (cond : Bool) (msg : String) : IO Unit := do
  if cond then
    IO.println s!"PASS: {msg}"
  else
    throw (IO.userError s!"FAIL: {msg}")

/-- Max abs error and max rel error (denominator clamped by 1e-6) between
    two tensors, computed in FP32. -/
private def maxErrors {s : Shape} {d e : DType} [DType.Numeric d] [DType.Numeric e]
    (got : Tensor { shape := s, dtype := d, device := device }) (expected : Tensor { shape := s, dtype := e, device := device }) : IO (Float × Float) := do
  let a := Tensor.toFloatArray got.toFloat32
  let b := Tensor.toFloatArray expected.toFloat32
  let mut maxAbs := 0.0
  let mut maxRel := 0.0
  for i in [:a.size] do
    let diff := (a[i]! - b[i]!).abs
    if !a[i]!.isFinite || !b[i]!.isFinite || !diff.isFinite then
      throw <| IO.userError "non-finite tensor comparison"
    maxAbs := max maxAbs diff
    maxRel := max maxRel (diff / (b[i]!.abs + 1e-6))
  pure (maxAbs, maxRel)

private def deviceLabel (device : Device) : String :=
  match device.kind with
  | .CPU => "cpu"
  | .CUDA i => s!"cuda:{i}"
  | .MPS => "mps"

private def findFixture : IO String := do
  let candidates := #[
    "tests/Tests/fixtures/laguna/nvfp4.safetensors",
    "../tests/Tests/fixtures/laguna/nvfp4.safetensors"
  ]
  for p in candidates do
    if ← System.FilePath.pathExists p then
      return p
  throw (IO.userError "nvfp4.safetensors fixture not found (run from repo root)")

/-- One packed matrix dequantized on `device` against the fixture's BF16 values. -/
private def runMatrixCase (path : String) (device : Device) : IO Unit := do
  let src ← Tyr.SafeTensors.Source.open path
  let bank : NVFP4.Bank (device := device) 1 64 128 := {
    packed := ((← src.loadAs "m_packed" ⟨#[64, 64], .UInt8⟩).reshape #[1, 64, 64]).to device
    scale := ((← src.loadAs "m_scales" ⟨#[64, 8], .Float8E4M3FN⟩).reshape #[1, 64, 8]).to device
    global := (← src.loadAs "m_global" ⟨#[1], .Float32⟩).to device }
  let expected := (← src.loadAs "m_expected" ⟨#[64, 128], .BFloat16⟩).to device
  let got := bank.dequantAt (by decide) ⟨0, by decide⟩ .BFloat16
  let (maxAbs, maxRel) ← maxErrors got expected
  IO.println s!"  dequantAt [{deviceLabel device}]: maxAbs={maxAbs} maxRel={maxRel}"
  check (maxAbs <= 1e-3) s!"dequantAt [{deviceLabel device}] maxAbs={maxAbs} <= 1e-3"

/-- A four-matrix bank dequantized on `device` against the fixture's BF16 values. -/
private def runBankCase (path : String) (device : Device) : IO Unit := do
  let src ← Tyr.SafeTensors.Source.open path
  let bank : NVFP4.Bank (device := device) 4 32 64 := {
    packed := (← src.loadAs "b_packed" ⟨#[4, 32, 32], .UInt8⟩).to device
    scale := (← src.loadAs "b_scales" ⟨#[4, 32, 4], .Float8E4M3FN⟩).to device
    global := (← src.loadAs "b_global" ⟨#[4], .Float32⟩).to device }
  let expected := (← src.loadAs "b_expected" ⟨#[4, 32, 64], .BFloat16⟩).to device
  let got := bank.dequant (by decide) .BFloat16
  let (maxAbs, maxRel) ← maxErrors got expected
  IO.println s!"  dequant [{deviceLabel device}]: maxAbs={maxAbs} maxRel={maxRel}"
  check (maxAbs <= 1e-3) s!"dequant [{deviceLabel device}] maxAbs={maxAbs} <= 1e-3"

def main : IO Unit := do
  let path ← findFixture
  IO.println s!"Using fixture: {path}"

  IO.println "-- NVFP4 bank dequantization on CPU"
  runMatrixCase path Device.CPU
  runBankCase path Device.CPU

  if ← Tyr.cudaIsAvailable then
    IO.println "-- NVFP4 bank dequantization on CUDA"
    let device ← Device.cuda 0
    runMatrixCase path device
    runBankCase path device
    Tyr.cudaSynchronize
  else
    IO.println "CUDA not available; skipped CUDA cases."

  IO.println "All Laguna NVFP4 dequantization tests passed."
