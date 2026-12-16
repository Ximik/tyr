/-
  Tyr/Lib/Optim/ManifoldMuon.lean

  Experimental Stiefel manifold variant of Muon.

  Design goals:
  - Keep matrix parameters on/near Stiefel via tangent projection + QR retraction.
  - Support an optional lightweight dual-ascent loop for tangent-constrained
    spectral-style updates.
  - Keep API shape close to NorMuon for easy experimentation.
-/
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Distributed
import Tyr.Lib.Optim.PolarExpress
import Tyr.Lib.Optim.NorMuon
import Tyr.Lib.Optim.Manifolds.Optimizer

namespace Tyr.Optim.ManifoldMuon

open Tyr

variable {d : DType} {dev : Device} [DType.RealFloating d]

/-- Dual solve backend used inside manifold-Muon. -/
inductive SolverKind where
  | dualAscent
  | fixedPoint
  deriving Repr, BEq

/-- Manifold-Muon configuration (experimental). -/
structure Config where
  /-- Base learning rate. -/
  lr : Float := 0.02
  /-- Momentum coefficient for Nesterov-style blending. -/
  momentum : Float := 0.95
  /-- Newton-Schulz iterations used by matrix-sign approximation. -/
  numIters : Nat := 5
  /-- Number of dual-ascent iterations for tangent-constrained solve. -/
  dualAscentSteps : Nat := 2
  /-- Step size for dual-ascent variable update. -/
  dualAscentLr : Float := 0.1
  /-- Solver backend for the tangent-constrained inner problem. -/
  solver : SolverKind := .dualAscent
  /-- Minimum inner iterations before checking stopping criteria. -/
  minSolveSteps : Nat := 1
  /-- Residual tolerance for tangent-constraint satisfaction. -/
  solveResidualTol : Float := 1e-4
  /-- Dual-variable delta tolerance for solver convergence. -/
  solveDualDeltaTol : Float := 1e-5
  /-- Damping used by fixed-point updates. -/
  fixedPointDamping : Float := 0.5
  /-- Whether to run distributed gradient averaging before local step. -/
  distributed : Bool := false
  deriving Repr

/-- Diagnostics for the inner tangent-constrained solve. -/
structure SolveDiagnostics where
  iterations : Nat := 0
  residual : Float := 0.0
  dualDelta : Float := 0.0
  dualObjective : Float := 0.0
  converged : Bool := false
  solver : SolverKind := .dualAscent
  deriving Repr

/-- Result of solving for a constrained manifold update direction. -/
structure SolveResult (m n : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  direction : Tensor ⟨#[m, n], dtype, device⟩
  dualVar : Tensor ⟨#[n, n], dtype, device⟩
  diagnostics : SolveDiagnostics
  deriving Repr

/-- Per-parameter state for Stiefel Manifold-Muon. -/
structure ParamState (m n : Nat) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  /-- Momentum buffer in ambient space. -/
  momentumBuffer : Option (Tensor ⟨#[m, n], dtype, device⟩) := none
  /-- Dual variable for tangent-constrained solve. -/
  dualVar : Option (Tensor ⟨#[n, n], dtype, device⟩) := none
  /-- Step counter. -/
  step : Nat := 0
  deriving Repr, TensorStruct

/-- Initialize per-parameter state. -/
def initParamState {m n : Nat} (_param : Tensor ⟨#[m, n], d, dev⟩) : ParamState m n d dev := {
  momentumBuffer := none
  dualVar := none
  step := 0
}

/-- Symmetric part of a square matrix. -/
def sym {n : Nat} (A : Tensor ⟨#[n, n], d, dev⟩) : Tensor ⟨#[n, n], d, dev⟩ :=
  Tensor.mulScalar (Tensor.add A (Tensor.transpose2d A)) 0.5

/-- Project an ambient matrix to the Stiefel tangent space at W. -/
def tangentProject {m n : Nat} (W : Tensor ⟨#[m, n], d, dev⟩) (G : Tensor ⟨#[m, n], d, dev⟩) :
    Tensor ⟨#[m, n], d, dev⟩ :=
  let XtG := Tensor.mm (Tensor.transpose2d W) G
  let correction := Tensor.mm W (sym XtG)
  Tensor.sub G correction

/-- Tangent-constraint residual matrix: `WᵀA + AᵀW`. -/
def tangentResidual {m n : Nat} (W : Tensor ⟨#[m, n], d, dev⟩) (A : Tensor ⟨#[m, n], d, dev⟩) :
    Tensor ⟨#[n, n], d, dev⟩ :=
  Tensor.add (Tensor.mm (Tensor.transpose2d W) A) (Tensor.mm (Tensor.transpose2d A) W)

private def solveConverged (cfg : Config) (iter residual dualDelta : Float) : Bool :=
  iter >= cfg.minSolveSteps.toFloat &&
    residual <= cfg.solveResidualTol &&
    dualDelta <= cfg.solveDualDeltaTol

/-- Dual objective estimate used for diagnostics. -/
private def dualObjectiveEstimate {m n : Nat} (W G : Tensor ⟨#[m, n], d, dev⟩)
    (lambda : Tensor ⟨#[n, n], d, dev⟩) : IO Float := do
  let lambdaPlus := Tensor.add lambda (Tensor.transpose2d lambda)
  let adjusted := Tensor.add G (Tensor.mulScalar (Tensor.mm W lambdaPlus) 2.0)
  pure (0.0 - (← IO.ofExcept (Tensor.nuclearNorm? adjusted)))

/--
Run lightweight dual ascent and return matrix-sign direction plus updated dual var.
-/
def solveDirectionDualAscent {m n : Nat}
    (W : Tensor ⟨#[m, n], d, dev⟩) (G : Tensor ⟨#[m, n], d, dev⟩)
    (dual0 : Tensor ⟨#[n, n], d, dev⟩) (cfg : Config)
    : IO (SolveResult m n d dev) := do
  let mut lambda := dual0
  let mut signedDir := G
  let mut residual := 1e30
  let mut dualDelta := 1e30
  let mut iterations : Nat := 0
  let mut converged := false
  for i in [:cfg.dualAscentSteps] do
    if !converged then
      let lambdaPrev := lambda
      let lambdaPlus := Tensor.add lambda (Tensor.transpose2d lambda)
      let adjusted := Tensor.add G (Tensor.mulScalar (Tensor.mm W lambdaPlus) 2.0)
      signedDir := PolarExpress.apply adjusted { numIters := cfg.numIters }
      let h := tangentResidual W signedDir
      lambda := Tensor.add lambda (Tensor.mulScalar h cfg.dualAscentLr)
      residual := Tensor.frobeniusNorm h
      dualDelta := Tensor.frobeniusNorm (Tensor.sub lambda lambdaPrev)
      iterations := i + 1
      converged := solveConverged cfg iterations.toFloat residual dualDelta
  let diag : SolveDiagnostics := {
    iterations := iterations
    residual := residual
    dualDelta := dualDelta
    dualObjective := ← dualObjectiveEstimate W G lambda
    converged := converged
    solver := .dualAscent
  }
  return { direction := signedDir, dualVar := lambda, diagnostics := diag }

/--
Fixed-point solver variant for `H(Λ)=0` style updates with damping.
-/
def solveDirectionFixedPoint {m n : Nat}
    (W : Tensor ⟨#[m, n], d, dev⟩) (G : Tensor ⟨#[m, n], d, dev⟩)
    (dual0 : Tensor ⟨#[n, n], d, dev⟩) (cfg : Config)
    : IO (SolveResult m n d dev) := do
  let mut lambda := dual0
  let mut signedDir := G
  let mut residual := 1e30
  let mut dualDelta := 1e30
  let mut iterations : Nat := 0
  let mut converged := false
  let damp := if cfg.fixedPointDamping < 0.0 then 0.0
    else if cfg.fixedPointDamping > 1.0 then 1.0 else cfg.fixedPointDamping
  for i in [:cfg.dualAscentSteps] do
    if !converged then
      let lambdaPrev := lambda
      let lambdaPlus := Tensor.add lambda (Tensor.transpose2d lambda)
      let adjusted := Tensor.add G (Tensor.mulScalar (Tensor.mm W lambdaPlus) 2.0)
      signedDir := PolarExpress.apply adjusted { numIters := cfg.numIters }
      let h := tangentResidual W signedDir
      let candidate := Tensor.sub lambda (Tensor.mulScalar h cfg.dualAscentLr)
      lambda := Tensor.add (Tensor.mulScalar lambda (1.0 - damp))
        (Tensor.mulScalar candidate damp)
      residual := Tensor.frobeniusNorm h
      dualDelta := Tensor.frobeniusNorm (Tensor.sub lambda lambdaPrev)
      iterations := i + 1
      converged := solveConverged cfg iterations.toFloat residual dualDelta
  let diag : SolveDiagnostics := {
    iterations := iterations
    residual := residual
    dualDelta := dualDelta
    dualObjective := ← dualObjectiveEstimate W G lambda
    converged := converged
    solver := .fixedPoint
  }
  return { direction := signedDir, dualVar := lambda, diagnostics := diag }

/-- Solve for direction using the configured inner solver backend. -/
def solveDirection {m n : Nat}
    (W : Tensor ⟨#[m, n], d, dev⟩) (G : Tensor ⟨#[m, n], d, dev⟩)
    (dual0 : Tensor ⟨#[n, n], d, dev⟩) (cfg : Config)
    : IO (SolveResult m n d dev) := do
  match cfg.solver with
  | .dualAscent => solveDirectionDualAscent W G dual0 cfg
  | .fixedPoint => solveDirectionFixedPoint W G dual0 cfg

/-- Retraction onto Stiefel using reduced QR. Tall matrices (`n ≤ m`) retract
    column-wise; wide matrices retract row-wise via the transposed projection,
    matching Muon's usual tall/wide handling. -/
def retractStiefel {m n : Nat} (W : Tensor ⟨#[m, n], d, dev⟩) : Tensor ⟨#[m, n], d, dev⟩ :=
  -- A matrix with no elements is its own retraction.
  if hEmpty : m = 0 ∨ n = 0 then W else
  have : NeZero m := ⟨fun h => hEmpty (.inl h)⟩
  have : NeZero n := ⟨fun h => hEmpty (.inr h)⟩
  if h : n ≤ m then
    (Tensor.qrReduced W h).1
  else
    let h' : m ≤ n := Nat.le_of_lt (Nat.lt_of_not_le h)
    Tensor.transpose2d (Tensor.qrReduced (Tensor.transpose2d W) h').1

/-- Single update step with inner-solver diagnostics. -/
def stepSingleWithDiagnostics {m n : Nat}
    (param : Tensor ⟨#[m, n], d, dev⟩)
    (grad : Tensor ⟨#[m, n], d, dev⟩)
    (state : ParamState m n d dev)
    (cfg : Config)
    (lrMul : Float := 1.0)
    : IO (Tensor ⟨#[m, n], d, dev⟩ × ParamState m n d dev × SolveDiagnostics) := do
  let gRaw := Tensor.detach grad

  -- Nesterov-style blend (aligned with NorMuon's momentum semantics).
  let newMomentum := NorMuon.updateMomentum gRaw state.momentumBuffer cfg.momentum
  let nesterovGrad := Tensor.add (Tensor.mulScalar gRaw (1.0 - cfg.momentum))
    (Tensor.mulScalar newMomentum cfg.momentum)

  -- Optional dual-ascent solve in ambient space.
  let support ← d.acquireConstantSupport dev
  let _ := support.down
  let dual0 := state.dualVar.getD (Tensor.zerosFor ⟨#[n, n], d, dev⟩)
  let (signedDir, dualVar', solveDiag) ←
    if cfg.dualAscentSteps == 0 then
      let signed := PolarExpress.apply nesterovGrad { numIters := cfg.numIters }
      let diag : SolveDiagnostics := {
        iterations := 0
        residual := Tensor.frobeniusNorm (tangentResidual param signed)
        dualDelta := 0.0
        dualObjective := ← dualObjectiveEstimate param nesterovGrad dual0
        converged := true
        solver := cfg.solver
      }
      pure (signed, dual0, diag)
    else
      let solveRes ← solveDirection param nesterovGrad dual0 cfg
      pure (solveRes.direction, solveRes.dualVar, solveRes.diagnostics)

  -- Enforce tangent constraint explicitly.
  let tangentDir := tangentProject param signedDir

  -- Keep step magnitude predictable.
  let fnorm := Tensor.frobeniusNorm tangentDir
  let tangentUnit :=
    if fnorm == 0.0 then
      tangentDir
    else
      Tensor.mulScalar tangentDir (1.0 / fnorm)

  let aspectScale := NorMuon.aspectRatioScale #[m, n]
  let effectiveLr := cfg.lr * lrMul * aspectScale

  -- Ambient update + Stiefel retraction.
  let updated := Tensor.sub param (Tensor.mulScalar tangentUnit effectiveLr)
  let retracted := retractStiefel updated
  let newParam ← Tensor.parameter (Tensor.detach retracted)

  let newState : ParamState m n d dev := {
    momentumBuffer := some newMomentum
    dualVar := some dualVar'
    step := state.step + 1
  }
  return (newParam, newState, solveDiag)

/-- Single local update step for a Stiefel-constrained matrix parameter. -/
def stepSingle {m n : Nat}
    (param : Tensor ⟨#[m, n], d, dev⟩)
    (grad : Tensor ⟨#[m, n], d, dev⟩)
    (state : ParamState m n d dev)
    (cfg : Config)
    (lrMul : Float := 1.0)
    : IO (Tensor ⟨#[m, n], d, dev⟩ × ParamState m n d dev) := do
  let (param', state', _) ← stepSingleWithDiagnostics param grad state cfg lrMul
  return (param', state')

/-- Local group update for homogeneous matrix shapes. -/
def stepGroupLocal {m n k : Nat}
    (params grads : Vector (Tensor ⟨#[m, n], d, dev⟩) k)
    (states : Vector (ParamState m n d dev) k)
    (cfg : Config)
    (lrMul : Float := 1.0)
    : IO (Vector (Tensor ⟨#[m, n], d, dev⟩) k × Vector (ParamState m n d dev) k) := do
  let steps ← (Vector.finRange k).mapM fun i =>
    stepSingle params[i] grads[i] states[i] cfg lrMul
  return (steps.map (·.1), steps.map (·.2))

/--
Distributed group update (prototype): all-reduce gradients then local manifold step.
-/
def stepDistributedGroup {m n k : Nat}
    (params grads : Vector (Tensor ⟨#[m, n], d, dev⟩) k)
    (states : Vector (ParamState m n d dev) k)
    (cfg : Config)
    (lrMul : Float := 1.0)
    : IO (Vector (Tensor ⟨#[m, n], d, dev⟩) k × Vector (ParamState m n d dev) k) := do
  if k = 0 then
    return (params, states)

  let isDist ← Distributed.isInitialized
  if !cfg.distributed || !isDist then
    return (← stepGroupLocal params grads states cfg lrMul)

  let worldSize ← Distributed.getWorldSize
  if worldSize <= 1 then
    return (← stepGroupLocal params grads states cfg lrMul)

  let reducedGrads ← grads.mapM fun g => Distributed.allReduce (Tensor.detach g) .avg
  stepGroupLocal params reducedGrads states cfg lrMul

/-- Measure average local step latency for one parameter (benchmark helper). -/
def benchmarkLocalStep {m n : Nat}
    (numSteps : Nat := 5)
    (cfg : Config := {})
    : IO Float := do
  let p0 ← Tensor.randn #[m, n]
  let p0 ← Tensor.parameter p0
  let mut p := retractStiefel p0
  let mut st := initParamState p

  let t0 ← IO.monoNanosNow
  for _ in [:numSteps] do
    let g ← Tensor.randn #[m, n]
    let (p', st') ← stepSingle p g st cfg
    p := p'
    st := st'
  let t1 ← IO.monoNanosNow

  let elapsed := (t1 - t0).toFloat / 1000000.0
  if numSteps == 0 then
    return elapsed
  else
    return elapsed / numSteps.toFloat

end Tyr.Optim.ManifoldMuon
