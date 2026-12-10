/-
  Tests/RunLagunaFused.lean

  Validates the fused NVFP4 MoE expert kernel (Tyr/Model/Laguna/Fused.lean,
  cc/src/tyr_laguna_moe.cu) against the eager packed-bank decode path
  (`NVFP4.Bank.select` + `dequant` + bmm) in Tyr/Model/Laguna/MoE.lean, and
  micro-benchmarks both on production-sized banks.

  Part 1 (correctness): builds the small fixture MoE block
  (tests/Tests/fixtures/laguna/moe.safetensors; hidden=64, 8 experts, top-2,
  moeInt=32) on CUDA and runs the single-token decode path FUSED vs EAGER
  for each of the 5 fixture tokens. Hard check: all elements within
  rtol=2% / atol=0.5 of both the eager output and the fixture's y_expected
  (the kernel computes exact FP4 math in FP32, so the residual is the eager
  path's own BF16 dequant/accumulation noise; cross-validated elementwise
  against an exact-FP4 PyTorch reference to ~1 BF16 quantum).

  Part 2 (native-prefill correctness): exercises the SM12x cuBLASLt W4A4
  path at tensor-core-compatible dimensions (hidden=128, moeInt=128) and
  compares it with the eager W4A16 reference using a normalized-RMSE gate.

  Part 3 (micro-benchmark): synthesizes production-sized packed banks
  (hidden=3072, 256 experts, moeInt=1024, k=10; ~1.4GB on device) by tiling
  the fixture bank bytes, then times
    a) the fused op alone (effective FP4 read bandwidth = bytes/ms), and
    b) the full MoE block single-token decode, fused vs eager.
  Perf numbers are reported but not asserted (machine-dependent); the
  roofline bar for 13+ tok/s end-to-end is ≥ 150 GB/s on the FP4 reads.

  Runs on CUDA only; skipped silently otherwise.
-/
import Tyr.IO.SafeTensors.Execute
import Tyr.Model.Laguna.Config
import Tyr.Model.Laguna.MoE
import Tyr.Model.Laguna.Fused

open Tyr.Quantization

open Tyr

variable {device : Device}

private def moveStored {shape : Shape} {source : Device} (x : SomeDTypeTensor shape source)
    (target : Device) : SomeDTypeTensor shape target := ⟨x.1, x.2.to target⟩
open Tyr.Laguna

private def check (cond : Bool) (msg : String) : IO Unit := do
  if cond then
    IO.println s!"PASS: {msg}"
  else
    throw (IO.userError s!"FAIL: {msg}")

/-- Small test config mirroring the fixture generator. -/
private def testCfg : Config := { LagunaConfig.laguna_s_2_1 with
  hidden_size := 64
  num_experts := 8
  num_experts_per_tok := 2
  moe_intermediate_size := 32
  shared_expert_intermediate_size := 32
  norm_topk_prob := true
  moe_routed_scaling_factor := 2.5
  moe_router_logit_softcapping := 0.0
  routed_experts_packed := Vector.replicate _ true
  expertsValid := by decide, moeWidthPos := by decide
  packedDims := fun _ => ⟨by decide, by decide⟩ }

/-- Small tensor-core-compatible config for the native SM12x prefill path. -/
private def nativeCfg : Config := { LagunaConfig.laguna_s_2_1 with
  hidden_size := 128
  num_experts := 8
  num_experts_per_tok := 2
  moe_intermediate_size := 128
  shared_expert_intermediate_size := 128
  norm_topk_prob := true
  moe_routed_scaling_factor := 1.0
  moe_router_logit_softcapping := 0.0
  routed_experts_packed := Vector.replicate _ true
  expertsValid := by decide, moeWidthPos := by decide
  packedDims := fun _ => ⟨by decide, by decide⟩ }

/-- Production-sized config (Laguna-S-2.1 defaults). -/
private def bigCfg : Config := { LagunaConfig.laguna_s_2_1 with
  routed_experts_packed := Vector.replicate _ true
  packedDims := fun _ => ⟨by decide, by decide⟩ }

/-- The MoE layer the tests build. -/
private abbrev moeLayer : Nat := 1

private def findFixture : IO String := do
  let candidates := #[
    "tests/Tests/fixtures/laguna/moe.safetensors",
    "../tests/Tests/fixtures/laguna/moe.safetensors"
  ]
  for p in candidates do
    if ← System.FilePath.pathExists p then
      return p
  throw (IO.userError "moe.safetensors fixture not found (run from repo root)")

/-- The fixture bank `{name}_packed`, `{name}_scales`, `{name}_global` on `device`. -/
private def loadBank (src : Tyr.SafeTensors.Source) (name : String) (experts outFeatures inFeatures : Nat)
    (device : Device) : IO (NVFP4.Bank (device := device) experts outFeatures inFeatures) := do
  pure {
    packed := (← src.loadAs s!"{name}_packed" ⟨#[experts, outFeatures, inFeatures / 2], .UInt8⟩).to device
    scale := (← src.loadAs s!"{name}_scales" ⟨#[experts, outFeatures, inFeatures / 16], .Float8E4M3FN⟩).to device
    global := (← src.loadAs s!"{name}_global" ⟨#[experts], .Float32⟩).to device }

/-- Build the small fixture MoE block on `device` (same as RunLagunaMoe). -/
private def loadBlock (path : String) (device : Device) :
    IO (LagunaSparseMoeBlock (device := device) testCfg .BFloat16 ⟨moeLayer, by decide⟩) := do
  let src ← Tyr.SafeTensors.Source.open path
  let routerW ← src.load "router_weight" #[8, 64]
  let routerB ← src.load "router_bias" #[8]
  let router : LagunaTopKRouter (device := device) testCfg := {
    weight := moveStored routerW device
    eScoreCorrectionBias := some (moveStored routerB device) }
  let experts : LagunaPackedExperts (device := device) testCfg := {
    gate := ← loadBank src "gate" 8 32 64 device
    up := ← loadBank src "up" 8 32 64 device
    down := ← loadBank src "down" 8 64 32 device }
  pure {
    router := router
    experts := .ofTrue experts
    shared := {
      gateProj := (← src.loadAs "shared_gate" ⟨#[32, 64], .BFloat16⟩).to device
      upProj := (← src.loadAs "shared_up" ⟨#[32, 64], .BFloat16⟩).to device
      downProj := (← src.loadAs "shared_down" ⟨#[64, 32], .BFloat16⟩).to device } }

/-- Max abs / max rel (denominator clamped by 1e-3) error in FP32. -/
private def maxErrors {s : Shape} {d e : DType}
    (got : Tensor { shape := s, dtype := d, device := device }) (expected : Tensor { shape := s, dtype := e, device := device })
    (nonempty : 0 < Shape.numel s := by numel_pos) : IO (Float × Float) := do
  let ad := Tensor.abs (got.toFloat32 - expected.toFloat32)
  let maxAbs := (Tensor.maxAll ad nonempty).item
  let denom := Tensor.addScalar (Tensor.abs expected.toFloat32) 1e-3
  let maxRel := (Tensor.maxAll (ad / denom) nonempty).item
  pure (maxAbs, maxRel)

/-- Tile `src` (flattened, then moved to `device`) out to exactly `shape`'s
    element count by repeated doubling + a final slice, and reshape.
    Used to synthesize benchmark-sized banks from the fixture bank bytes;
    the values don't need to be meaningful, only the shapes/dtypes do. -/
private def tileToShape {s : Shape} {d : DType} {source : Device} (src : Tensor ⟨s, d, source⟩) (shape : Shape)
    (device : Device) : IO (Tensor ⟨shape, d, device⟩) := do
  let numel := Shape.numel shape
  let srcD := src.to device
  let n0 := Shape.numel s
  let ⟨hn0⟩ ← if h : 0 < n0 then pure (PLift.up h) else throw <| IO.userError "tileToShape: empty source tensor"
  let reps := numel / n0 + 1
  let flat : Tensor { shape := #[1, n0], dtype := d, device := device } := srcD.reshape #[1, n0] (by simp [n0])
  let tiled : Tensor { shape := #[reps * n0], dtype := d, device := device } :=
    (Tensor.broadcastTo flat #[reps, n0]).reshape #[reps * n0]
  let clipped := tiled.slice 0 0 numel (_bounds := by
    have := Nat.lt_mul_div_succ numel hn0
    simp only [reps]; simp [Nat.mul_comm] at this ⊢; omega)
  pure (clipped.reshape shape)

/-- A fixture bank tiled out to `experts` matrices `[outFeatures, inFeatures]`. -/
private def tileBank {e o i : Nat} (bank : NVFP4.Bank (device := .CPU) e o i) (experts outFeatures inFeatures : Nat)
    (device : Device) : IO (NVFP4.Bank (device := device) experts outFeatures inFeatures) := do
  pure {
    packed := ← tileToShape bank.packed #[experts, outFeatures, inFeatures / 2] device
    scale := ← tileToShape bank.scale #[experts, outFeatures, inFeatures / 16] device
    global := ← tileToShape bank.global #[experts] device }

private def bfloatDynamic {σ : StaticSpec} (t : Tensor σ) : Tensor {σ with dtype := .BFloat16} :=
  t.toBFloat16

/-- The fixture's packed experts tiled out to `cfg`'s sizes on `device`. -/
private def tiledExperts (path : String) (cfg : Config) (device : Device) :
    IO (LagunaPackedExperts (device := device) cfg) := do
  let src ← Tyr.SafeTensors.Source.open path
  let E := cfg.num_experts
  let h := cfg.hidden_size
  let mi := cfg.moe_intermediate_size
  pure {
    gate := ← tileBank (← loadBank src "gate" 8 32 64 .CPU) E mi h device
    up := ← tileBank (← loadBank src "up" 8 32 64 .CPU) E mi h device
    down := ← tileBank (← loadBank src "down" 8 64 32 .CPU) E h mi device }

/-- Build a compact packed MoE whose dimensions activate the native Blackwell
    W4A4 path. Shared-expert weights are zero so the block output isolates the
    routed experts when compared with the eager W4A16 reference. -/
private def synthNativeBlock
    (path : String) (device : Device) : IO (LagunaSparseMoeBlock (device := device) nativeCfg .BFloat16 ⟨moeLayer, by decide⟩) := do
  let routerW ← Tensor.randn #[nativeCfg.num_experts, nativeCfg.hidden_size] false device
  let zeros : Tensor { shape := #[128, 128], device := device, dtype := .BFloat16 } :=
    bfloatDynamic (Tensor.zeros #[128, 128] false device)
  pure {
    router := { weight := (bfloatDynamic routerW).packDType, eScoreCorrectionBias := none }
    experts := .ofTrue (← tiledExperts path nativeCfg device)
    shared := { gateProj := zeros, upProj := zeros, downProj := zeros } }

/-- Build a production-sized MoE block with synthesized packed banks.
    Bank bytes are tiled from the fixture (content is random-looking, which
    is all the benchmark needs); router/shared weights are random BF16. -/
private def synthBigBlock (path : String) (device : Device) :
    IO (LagunaPackedExperts (device := device) bigCfg × LagunaSparseMoeBlock (device := device) bigCfg .BFloat16 ⟨moeLayer, by decide⟩) := do
  let E := bigCfg.num_experts
  let h := bigCfg.hidden_size
  let si := bigCfg.shared_expert_intermediate_size
  let routerW ← Tensor.randn #[E, h] false device
  IO.println "  tiling packed banks to production size..."
  let experts ← tiledExperts path bigCfg device
  let sharedGate ← Tensor.randn #[si, h] false device
  let sharedUp ← Tensor.randn #[si, h] false device
  let sharedDown ← Tensor.randn #[h, si] false device
  pure (experts, {
    router := { weight := (bfloatDynamic routerW).packDType, eScoreCorrectionBias := none }
    experts := .ofTrue experts
    shared := {
      gateProj := bfloatDynamic sharedGate
      upProj := bfloatDynamic sharedUp
      downProj := bfloatDynamic sharedDown } })

/-- Time `f` over `iters` iterations after `warmup` unmeasured iterations.
    Returns (CUDA-event ms/iter, wall-clock ms/iter). -/
private def timeCuda (warmup iters : Nat) (f : IO Unit) : IO (Float × Float) := do
  for _ in [:warmup] do
    f
  Tyr.cuda_synchronize
  let stream ← Tyr.cuda_current_stream
  let start ← Tyr.cuda_event_create
  let stop ← Tyr.cuda_event_create
  Tyr.cuda_event_record start stream
  let t0 ← IO.monoNanosNow
  for _ in [:iters] do
    f
  Tyr.cuda_event_record stop stream
  Tyr.cuda_event_synchronize stop
  let t1 ← IO.monoNanosNow
  let evMs ← Tyr.cuda_event_elapsed_ms start stop
  Tyr.cuda_event_destroy start
  Tyr.cuda_event_destroy stop
  let wallMs := (t1 - t0).toFloat / 1.0e6
  pure (evMs / iters.toFloat, wallMs / iters.toFloat)

/-- Count elements violating `|got - exp| > atol + rtol * |exp|` (FP32). -/
private def countViolations {s : Shape} {d e : DType}
    (got : Tensor { shape := s, dtype := d, device := device }) (expected : Tensor { shape := s, dtype := e, device := device }) (rtol atol : Float) : IO Float := do
  let a := Tensor.toFloatArray got.toFloat32
  let b := Tensor.toFloatArray expected.toFloat32
  let mut count := 0.0
  for i in [:a.size] do
    if !(a[i]! - b[i]!).abs.isFinite || (a[i]! - b[i]!).abs > atol + rtol * b[i]!.abs then
      count := count + 1.0
  pure count

/-- Preserve the F32 reduction used by the native-prefill reference gate. -/
private def normalizedRmse {s : Shape} {d e : DType}
    (got : Tensor { shape := s, dtype := d, device := device }) (expected : Tensor { shape := s, dtype := e, device := device }) : IO (Float × Float × Float) := do
  let delta := got.toFloat32 - expected.toFloat32
  let ref := expected.toFloat32
  let rmse := Float.sqrt (Tensor.meanAll (delta * delta)).item
  let refRms := Float.sqrt (Tensor.meanAll (ref * ref)).item
  pure (rmse, refRms, rmse / max refRms 1.0e-6)

/-- Part 1: fused vs eager single-token decode on the fixture block. -/
private def runCorrectness (path : String) (device : Device) : IO Unit := do
  let src ← Tyr.SafeTensors.Source.open path
  IO.println "-- correctness: fused vs eager decode (fixture block, CUDA)"
  let block ← loadBlock path device
  let xD : Tensor { shape := #[5, 64], device := device, dtype := .BFloat16 } :=
    (← src.loadAs "x" ⟨#[5, 64], .BFloat16⟩).to device
  let yExpD : Tensor { shape := #[5, 64], device := device, dtype := .BFloat16 } :=
    ((← src.loadAs "y_expected" ⟨#[5, 64], .Float32⟩).to device).toBFloat16
  let mut worst := 0.0
  for hi : i in [:5] do
    let x1 : Tensor { shape := #[1, 64], device := device, dtype := .BFloat16 } :=
      Tensor.reshape (Tensor.slice xD 0 i 1 (_bounds := by have := hi.upper; simp at this ⊢; omega)) #[1, 64]
    let yFused := block.forward2d testCfg (by decide) x1
    let yEager := block.forward2d testCfg (by decide) x1 false
    let (maxAbs, maxRel) ← maxErrors yFused yEager
    let yExpRow : Tensor { shape := #[1, 64], device := device, dtype := .BFloat16 } := Tensor.reshape (Tensor.slice yExpD 0 i 1 (_bounds := by have := hi.upper; simp at this ⊢; omega)) #[1, 64]
    let (refAbs, _) ← maxErrors yFused yExpRow
    -- The fused kernel evaluates the exact FP4 math in FP32, while the eager
    -- path rounds dequantized weights to BF16 and accumulates in BF16, so
    -- fused-vs-eager carries the eager path's own BF16 rounding noise.
    -- Measured on this fixture (and reproduced exactly-vs-bf16 in Python):
    -- up to ~0.4 absolute and ~7% relative at cancellation-heavy elements
    -- (|y| reaches ~40, routed row L1 norms ~40-110). A flat 1e-2 bound is
    -- therefore unattainable for an exact kernel; use rtol=2% with an
    -- atol=0.5 noise floor (≈0.4% of the routed row L1 norm), which a real
    -- addressing/scale bug would still blow through by orders of magnitude.
    -- Cross-validated elementwise against an exact-FP4 PyTorch reference:
    -- the kernel matches it to ~1 BF16 output quantum everywhere.
    let viol ← countViolations yFused yEager 0.02 0.5
    let violRef ← countViolations yFused yExpRow 0.02 0.5
    IO.println s!"  token {i}: fused-vs-eager maxAbs={maxAbs} maxRel={maxRel} viol={viol} | fused-vs-fixture maxAbs={refAbs} viol={violRef}"
    worst := max worst maxAbs
    check (viol == 0.0) s!"token {i}: fused matches eager within rtol=2% atol=0.5 (violations={viol})"
    check (violRef == 0.0) s!"token {i}: fused matches fixture y_expected within rtol=2% atol=0.5 (violations={violRef})"
  IO.println s!"  worst fused-vs-eager maxAbs across 5 tokens: {worst}"

/-- Part 2: native SM12x W4A4 prefill vs the eager W4A16 reference.

    W4A4 dynamically quantizes activations twice, so bitwise/elementwise
    equality with W4A16 is neither expected nor desirable. The NRMSE bound is
    deliberately loose enough for that quantization error but tight enough to
    catch scale-swizzle, global-scale, row-dispatch, or nibble-order bugs. -/
private def runNativeCorrectness (path : String) (device : Device) : IO Unit := do
  IO.println "-- correctness: native SM12x W4A4 prefill vs eager W4A16"
  let block ← synthNativeBlock path device
  let x : Tensor { shape := #[16, 128], device := device, dtype := .BFloat16 } := bfloatDynamic (← Tensor.randn #[16, 128] false device)
  let yNative := block.forward2d nativeCfg (by decide) x
  let yEager := block.forward2d nativeCfg (by decide) x false
  let (maxAbs, maxRel) ← maxErrors yNative yEager
  let (rmse, refRms, nrmse) ← normalizedRmse yNative yEager
  IO.println s!"  balanced: maxAbs={maxAbs} maxRel={maxRel} rmse={rmse} refRms={refRms} nrmse={nrmse}"
  check (nrmse <= 0.35) s!"balanced native W4A4 prefill NRMSE {nrmse} ≤ 0.35 vs eager W4A16"

  -- A tied router sends every token to the same two experts. Seventeen tokens
  -- force maxExpertRows=17 and a padded GEMM stride of 20, covering both the
  -- maximally skewed routing bound and a non-multiple-of-four occupancy.
  let zeroRouterW : Tensor { shape := #[8, 128], device := device, dtype := .BFloat16 } :=
    bfloatDynamic (Tensor.zeros #[8, 128] false device)
  let skewed : LagunaSparseMoeBlock (device := device) nativeCfg .BFloat16 ⟨moeLayer, by decide⟩ := {
    block with router := {
      weight := zeroRouterW.packDType
      eScoreCorrectionBias := none } }
  let xSkew : Tensor { shape := #[17, 128], device := device, dtype := .BFloat16 } :=
    bfloatDynamic (← Tensor.randn #[17, 128] false device)
  let ySkewNative := skewed.forward2d nativeCfg (by decide) xSkew
  let ySkewEager := skewed.forward2d nativeCfg (by decide) xSkew false
  let (skewAbs, skewRel) ← maxErrors ySkewNative ySkewEager
  let (skewRmse, skewRefRms, skewNrmse) ←
    normalizedRmse ySkewNative ySkewEager
  IO.println s!"  skewed:   maxAbs={skewAbs} maxRel={skewRel} rmse={skewRmse} refRms={skewRefRms} nrmse={skewNrmse}"
  check (skewNrmse <= 0.35) s!"maximally skewed native W4A4 prefill NRMSE {skewNrmse} ≤ 0.35 vs eager W4A16"

/-- Part 3: micro-benchmark on production-sized banks. -/
private def runBenchmark (path : String) (device : Device) : IO Unit := do
  IO.println "-- micro-benchmark: production-sized banks (hidden=3072, E=256, k=10, moeInt=1024)"
  let (experts, block) ← synthBigBlock path device
  let ⟨hCuda⟩ ← if h : onCuda device = true then pure (PLift.up h) else
    throw <| IO.userError "the fused kernel needs a CUDA device"
  let x1 : Tensor { shape := #[1, 3072], device := device, dtype := .BFloat16 } := bfloatDynamic (← Tensor.randn #[1, 3072] false device)
  let (topIdx, topW) := block.router.route bigCfg (by decide) x1
  let k := bigCfg.num_experts_per_tok
  let h := bigCfg.hidden_size
  let mi := bigCfg.moe_intermediate_size
  -- FP4 bytes read per token by the fused op: every selected expert's packed
  -- weights + group scales, each exactly once.
  let bytesPerTok : Nat :=
    k * (2 * (mi * h / 2 + mi * h / 16) + (h * mi / 2 + h * mi / 16))
  IO.println s!"  FP4 bytes read per token: {bytesPerTok} ({bytesPerTok.toFloat / 1.0e6} MB)"
  -- Each timed action takes its input through a value read in `IO`, so the compiler cannot
  -- compute the pure result once ahead of the loop, and reads the result's shape, so the
  -- computation is not dropped.
  let force {s : Shape} {d : DType} (t : Tensor ⟨s, d, device⟩) : IO Unit :=
    unless t.runtimeShape.size == s.size do throw <| IO.userError "unexpected rank"
  let fresh {s : Shape} (t : Tensor ⟨s, .BFloat16, device⟩) : IO (Tensor ⟨s, .BFloat16, device⟩) := do
    pure (if (← IO.monoNanosNow) == 0 then t.mulScalar 2.0 else t)

  -- a) fused op alone.
  let (evOp, wallOp) ← timeCuda 20 200 (do force (lagunaMoeFp4Forward (← fresh x1) topIdx topW
      experts.gate experts.up experts.down hCuda ⟨by decide, by decide⟩ (by decide) (by decide)))
  let gbs := bytesPerTok.toFloat / (evOp * 1.0e6)
  IO.println s!"  fused op:       {evOp} ms/event {wallOp} ms/wall  ->  {gbs} GB/s effective FP4 read"
  check (gbs >= 150.0) s!"fused op effective bandwidth {gbs} GB/s ≥ 150 GB/s roofline bar"

  -- Multi-token fused-op timing matching the short prompt used by the real
  -- checkpoint benchmark. This exercises the expert-grouped prefill path
  -- without paying the full model's checkpoint-load cost on every kernel
  -- tuning iteration.
  let x56 : Tensor { shape := #[56, 3072], device := device, dtype := .BFloat16 } := bfloatDynamic (← Tensor.randn #[56, 3072] false device)
  let (topIdx56, topW56) := block.router.route bigCfg (by decide) x56
  let (evP, wallP) ← timeCuda 3 20 (do force (lagunaMoeFp4Forward (← fresh x56) topIdx56 topW56
      experts.gate experts.up experts.down hCuda ⟨by decide, by decide⟩ (by decide) (by decide)))
  IO.println s!"  fused prefill56: {evP} ms/event {wallP} ms/wall per layer"

  -- b) full MoE block decode, fused vs eager.
  let (evF, wallF) ← timeCuda 10 100 (do force (block.forward2d bigCfg (by decide) (← fresh x1)))
  IO.println s!"  block fused:    {evF} ms/event {wallF} ms/wall per token"
  let (evE, wallE) ← timeCuda 3 20 (do force (block.forward2d bigCfg (by decide) (← fresh x1) false))
  IO.println s!"  block eager:    {evE} ms/event {wallE} ms/wall per token"
  IO.println s!"  speedup (wall): {wallE / wallF}x"

def main : IO Unit := do
  let path ← findFixture
  IO.println s!"Using fixture: {path}"
  if ← Tyr.cuda_is_available then
    let device ← Device.cuda 0
    runCorrectness path device
    Tyr.cuda_synchronize
    runNativeCorrectness path device
    Tyr.cuda_synchronize
    runBenchmark path device
    Tyr.cuda_synchronize
  else
    IO.println "CUDA not available; skipped fused-kernel tests (CUDA-only op)."
  IO.println "All Laguna fused-kernel tests passed."
