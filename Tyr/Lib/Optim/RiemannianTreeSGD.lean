import Tyr.Lib.Optim
import Tyr.Lib.Optim.Modular.MetricFactor
import Tyr.Core.Typed.Indices

namespace Tyr.Optim.RiemannianTreeSGD

open Tyr

variable {device : Device}
open Tyr.Optim.Modular

/-- Whole-model diagnostics for one tree-structured Riemannian step. -/
structure StepDiagnostics where
  gradientNorm : Float := 0.0
  factorRank : Nat := 0
  /-- `‖inner‖₂ · ‖inner⁻¹‖₂`; `none` for a rank-0 factor, whose inner matrix is empty. -/
  innerConditionEstimate : Option Float := none
  residualNorm : Float := 0.0
  updateNorm : Float := 0.0
  deriving Repr

/-- Result of one tree-structured Riemannian update. -/
structure StepResult (Params : Type) (s : Shape) where
  params : Params
  prediction : Tensor { shape := s, dtype := .Float32, device := device }
  diagnostics : StepDiagnostics := {}
  loss : Float := 0.0

private abbrev shapeNumel (s : Shape) : Nat :=
  Shape.numel s

private def treeDot [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (x y : α) : Float :=
  let prod := FloatingTensorStruct.zipWith Tensor.mul x y
  FloatingTensorStruct.fold (fun t acc => acc + Tensor.item (Tensor.sumAll t)) 0.0 prod

private def clipScale [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (x : α) (maxNorm : Float) : α :=
  let sqNorm := treeDot x x
  let norm := Float.sqrt sqNorm
  if norm <= maxNorm || norm == 0.0 then
    x
  else
    TensorStruct.scale x (maxNorm / norm)

private def applyMass [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (mass : α) (x : α) : α :=
  FloatingTensorStruct.zipWith Tensor.mul mass x

private def applyInvMass [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (mass : α) (x : α) : α :=
  FloatingTensorStruct.zipWith (fun d v => by simpa using Tensor.div v d) mass x

private def weightedInvDot [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (mass : α) (x y : α) : Float :=
  treeDot (applyInvMass mass x) y

/-- Tree-valued low-rank factor on parameter space. -/
structure TreeMetricFactor (Params : Type) (rank : Nat) where
  rows : Vector Params rank

namespace TreeMetricFactor

def apply {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params] {rank : Nat}
    (K : TreeMetricFactor Params rank)
    (x : Params) : Tensor { shape := #[rank], dtype := .Float32, device := .CPU } :=
  let coeffs := K.rows.toArray.map (treeDot · x)
  Tensor.reshape (Tensor.fromFloatArray coeffs) #[rank]

def applyTranspose {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params] {rank : Nat}
    (K : TreeMetricFactor Params rank)
    (prototype : Params)
    (coeffs : Tensor { shape := #[rank], dtype := .Float32, device := .CPU }) : Params :=
  Id.run do
    let mut acc := TensorStruct.map Tensor.zerosLike prototype
    for i in List.finRange rank do
      let coeff1 := Tensor.slice coeffs 0 i.val 1
      let coeff := Tensor.item (Tensor.sumAll coeff1)
      let row := K.rows[i]
      acc := TensorStruct.add acc (TensorStruct.scale row coeff)
    pure acc

def woodburyInner {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params] {rank : Nat}
    (mass : Params)
    (K : TreeMetricFactor Params rank) : Tensor { shape := #[rank, rank], dtype := .Float32, device := .CPU } :=
  let entries : Array Float := Array.ofFn (n := rank * rank) fun k =>
    have hRank : 0 < rank := Nat.pos_of_ne_zero (by rintro rfl; exact absurd k.isLt (by simp))
    let i : Fin rank := ⟨k.val / rank, Nat.div_lt_of_lt_mul k.isLt⟩
    let j : Fin rank := ⟨k.val % rank, Nat.mod_lt _ hRank⟩
    let entry := weightedInvDot mass K.rows[j] K.rows[i]
    if i.val == j.val then entry + 1.0 else entry
  Tensor.fromFloatArrayShaped entries #[rank, rank] (by simp [entries])

def applyRegularized {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params] {rank : Nat}
    (mass : Params)
    (K : TreeMetricFactor Params rank)
    (x : Params) : Params :=
  TensorStruct.add (applyMass mass x) (K.applyTranspose x (K.apply x))

/-- Solve the regularized system with the Woodbury identity; fails where the inner
    matrix cannot be inverted. -/
def solveWoodbury? {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params] {rank : Nat}
    (mass : Params)
    (K : TreeMetricFactor Params rank)
    (g : Params) : Except String Params := do
  let inner := K.woodburyInner mass
  let innerInv ← Tensor.inv? inner
  let base := applyInvMass mass g
  let correctionArg := K.apply base
  let correctionInner : Tensor { shape := #[rank], dtype := .Float32, device := .CPU } :=
    Tensor.reshape (Tensor.mm innerInv (Tensor.reshape correctionArg #[rank, 1])) #[rank]
  let correction := applyInvMass mass (K.applyTranspose g correctionInner)
  pure (TensorStruct.sub base correction)

end TreeMetricFactor

private def paramVjpFromPrepared [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params] {s : Shape}
    (output : Tensor { shape := s, dtype := .Float32, device := device })
    (params : Params)
    (adjOutput : Tensor { shape := s, dtype := .Float32, device := device })
    (retainGraph : Bool := false) : IO Params := do
  let gradient ← TensorStruct.grad output params (Tensor.detach adjOutput)
    (retainGraph := some retainGraph)
  pure (TensorStruct.detach gradient)

private def buildTreeFactorFromCotangentRows [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params] {s : Shape} {rank : Nat}
    (output : Tensor { shape := s, dtype := .Float32, device := device })
    (params : Params)
    (rows : Vector (Tensor { shape := s, dtype := .Float32, device := device }) rank) :
    IO (TreeMetricFactor Params rank) := do
  -- Each row shares the forward graph; the final pullback releases it.
  let pulled ← rows.mapIdxM fun i row => paramVjpFromPrepared output params row (i + 1 < rank)
  pure { rows := pulled }

private def buildTreeFactorFromOutputFactor [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params] {s : Shape} {rank : Nat}
    (output : Tensor { shape := s, dtype := .Float32, device := device })
    (params : Params)
    (outputFactor : MetricFactor rank (shapeNumel s) .Float32 device) : IO (TreeMetricFactor Params rank) := do
  let rows :=
    Vector.ofFn (n := rank) fun i =>
      let rowFlat : Tensor { shape := #[shapeNumel s], dtype := .Float32, device := device } :=
        Tensor.reshape (Tensor.slice outputFactor.matrix 0 i 1)
          #[shapeNumel s]
      Tensor.reshape rowFlat s (by simp)
  buildTreeFactorFromCotangentRows output params rows

private def finalizePreparedStepWithTreeFactor
    {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params]
    {s : Shape} {rank : Nat}
    (params : Params)
    (predictionReq : Tensor { shape := s, dtype := .Float32, device := device })
    (mass : Params)
    (factor : TreeMetricFactor Params rank)
    (gradient : Params)
    (lr : Float)
    : IO (StepResult (device := device) Params s) := do
  let update ← IO.ofExcept (TreeMetricFactor.solveWoodbury? mass factor gradient)
  let inner := TreeMetricFactor.woodburyInner mass factor
  let innerInv ← IO.ofExcept (Tensor.inv? inner)
  let residual := TreeMetricFactor.applyRegularized mass factor update |> fun x => TensorStruct.sub x gradient
  let params' ← Tyr.Optim.apply_updates params (TensorStruct.scale update (-lr))
  pure {
    params := params'
    prediction := Tensor.detach predictionReq
    diagnostics := {
      gradientNorm := Float.sqrt (treeDot gradient gradient)
      factorRank := rank
      innerConditionEstimate := ←
        if h : rank = 0 then pure none
        else do
          haveI : NeZero rank := ⟨h⟩
          return some ((← IO.ofExcept (Tensor.spectralNorm? inner)) * (← IO.ofExcept (Tensor.spectralNorm? innerInv)))
      residualNorm := Float.sqrt (treeDot residual residual)
      updateNorm := Float.sqrt (treeDot update update)
      }
  }

private def stepPreparedWithFactorAndMass
    {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params]
    {s : Shape} {rank : Nat}
    (params : Params)
    (paramsReq : Params)
    (predictionReq : Tensor { shape := s, dtype := .Float32, device := device })
    (mass : Params)
    (outputFactor : MetricFactor rank (shapeNumel s) .Float32 device)
    (outputCotangent : Tensor { shape := s, dtype := .Float32, device := device })
    (lr : Float)
    : IO (StepResult (device := device) Params s) := do
  let gradient ← paramVjpFromPrepared predictionReq paramsReq outputCotangent (rank != 0)
  let factor ← buildTreeFactorFromOutputFactor predictionReq paramsReq outputFactor
  finalizePreparedStepWithTreeFactor params predictionReq mass factor gradient lr

/-- Whole-model tree step with explicit output cotangent and output-space factor. -/
def stepWithFactorAndMass
    {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params]
    {s : Shape} {rank : Nat}
    (params : Params)
    (forward : Params → IO (Tensor { shape := s, dtype := .Float32, device := device }))
    (mass : Params)
    (outputFactor : MetricFactor rank (shapeNumel s) .Float32 device)
    (outputCotangent : Tensor { shape := s, dtype := .Float32, device := device })
    (lr : Float)
    : IO (StepResult (device := device) Params s) := do
  let paramsReq ← TensorStruct.makeLeafParams params
  let predictionReq ← forward paramsReq
  stepPreparedWithFactorAndMass
    params paramsReq predictionReq mass outputFactor outputCotangent lr

/-- Whole-model tree step with unit diagonal mass. -/
def stepWithFactor
    {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params]
    {s : Shape} {rank : Nat}
    (params : Params)
    (forward : Params → IO (Tensor { shape := s, dtype := .Float32, device := device }))
    (outputFactor : MetricFactor rank (shapeNumel s) .Float32 device)
    (outputCotangent : Tensor { shape := s, dtype := .Float32, device := device })
    (lr : Float)
    : IO (StepResult (device := device) Params s) := do
  let mass := TensorStruct.map Tensor.onesLike params
  stepWithFactorAndMass params forward mass outputFactor outputCotangent lr

private def prepareCrossEntropyStep
    {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params]
    {batch seq vocab : Nat}
    (params : Params)
    (forward : Params → IO (Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device }))
    (targets : Indices #[batch, seq] vocab device)
    (hTokens : 0 < batch * seq)
    : IO (Params × Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device } × Tensor { shape := #[], dtype := .Float32, device := device } ×
        Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device }) := do
  let paramsReq ← TensorStruct.makeLeafParams params
  let predictionReq ← forward paramsReq
  let logitsFlat : Tensor { shape := #[batch * seq, vocab], dtype := .Float32, device := device } :=
    Tensor.reshape predictionReq #[batch * seq, vocab]
  let targetsFlat := targets.reshape #[batch * seq]
  let lossT := Tensor.crossEntropy logitsFlat targetsFlat hTokens
  let outputCotangent ← Tensor.grad lossT predictionReq (Tensor.onesLike lossT)
  pure (paramsReq, predictionReq, lossT, Tensor.detach outputCotangent)

private def sampledFisherCotangentRows
    {batch seq vocab : Nat}
    (predictionReq : Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device })
    (probeCount : Nat) (hVocab : 0 < vocab)
    : IO (Vector (Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device }) probeCount) := do
  if probeCount == 0 then
    throw <| IO.userError "RiemannianTreeSGD.stepCrossEntropySampledFisher requires probeCount > 0"
  let tokenCount := batch * seq
  let probs3d := Tensor.detach (Tensor.softmax predictionReq)
  let probs : Tensor { shape := #[tokenCount, vocab], dtype := .Float32, device := device } := Tensor.reshape probs3d #[tokenCount, vocab]
  let scale := 1.0 / Float.sqrt probeCount.toFloat
  let srcOnes0 : Tensor { shape := #[tokenCount, 1], dtype := .Float32, device := device } := Tensor.ones #[tokenCount, 1] false device
  let srcOnes := srcOnes0
  let rec sampleRows (n : Nat) : IO { rows : List (Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device }) // rows.length = n } := do
    match n with
    | 0 => pure ⟨[], by simp⟩
    | n + 1 =>
      let sampledIdx ← Tensor.multinomial probs 1 false
      let base : Tensor { shape := #[tokenCount, vocab], dtype := .Float32, device := device } := Tensor.zerosLike probs
      let sampledOneHot := Tensor.scatter2d base 1 sampledIdx srcOnes
      let rowFlat := Tensor.mulScalar (Tensor.sub sampledOneHot probs) scale
      let row : Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device } := Tensor.reshape rowFlat #[batch, seq, vocab]
      let ⟨rest, hRest⟩ ← sampleRows n
      pure ⟨row :: rest, by simp [hRest]⟩
  let ⟨rowsList, hRowsList⟩ ← sampleRows probeCount
  let rows := rowsList.toArray
  have hRows : rows.size = probeCount := by
    simp [rows, hRowsList]
  pure ⟨rows, hRows⟩

private def sampledFisherTreeFactor
    {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params]
    {batch seq vocab : Nat} {rank : Nat}
    (predictionReq : Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device })
    (paramsReq : Params)
    (rows : Vector (Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device }) rank)
    : IO (TreeMetricFactor Params rank) :=
  buildTreeFactorFromCotangentRows predictionReq paramsReq rows

/-- Cross-entropy step for tensor-logit models with unit diagonal mass. -/
def stepCrossEntropy
    {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params]
    {batch seq vocab : Nat}
    (params : Params)
    (forward : Params → IO (Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device }))
    (targets : Indices #[batch, seq] vocab device)
    (hTokens : 0 < batch * seq)
    (lr : Float)
    (gradClip : Float := 0.0)
    : IO (StepResult (device := device) Params #[batch, seq, vocab]) := do
  let (paramsReq, predictionReq, lossT, outputCotangent) ←
    prepareCrossEntropyStep params forward targets hTokens
  let outDim := shapeNumel #[batch, seq, vocab]
  let outputFactor : MetricFactor outDim outDim .Float32 device :=
    { matrix := Tensor.eyeFor .Float32 device }
  let mass := TensorStruct.map Tensor.onesLike params
  if gradClip > 0.0 then
    let gradient ← paramVjpFromPrepared predictionReq paramsReq outputCotangent (outDim != 0)
    let paramGrad := clipScale gradient gradClip
    let factor ← buildTreeFactorFromOutputFactor predictionReq paramsReq outputFactor
    let update ← IO.ofExcept (TreeMetricFactor.solveWoodbury? mass factor paramGrad)
    let inner := TreeMetricFactor.woodburyInner mass factor
    let innerInv ← IO.ofExcept (Tensor.inv? inner)
    let residual := TreeMetricFactor.applyRegularized mass factor update |> fun x => TensorStruct.sub x paramGrad
    let params' ← Tyr.Optim.apply_updates params (TensorStruct.scale update (-lr))
    pure {
      params := params'
      prediction := Tensor.detach predictionReq
      diagnostics := {
        gradientNorm := Float.sqrt (treeDot paramGrad paramGrad)
        factorRank := outDim
        innerConditionEstimate := ←
        if h : outDim = 0 then pure none
        else do
          haveI : NeZero outDim := ⟨h⟩
          return some ((← IO.ofExcept (Tensor.spectralNorm? inner)) * (← IO.ofExcept (Tensor.spectralNorm? innerInv)))
        residualNorm := Float.sqrt (treeDot residual residual)
        updateNorm := Float.sqrt (treeDot update update)
      }
      loss := Tensor.item lossT
    }
  else
    let result ← stepPreparedWithFactorAndMass
      (rank := outDim)
      params paramsReq predictionReq mass outputFactor outputCotangent lr
    pure { result with loss := Tensor.item lossT }

/-- Cross-entropy step using a sampled logits-Fisher pullback factor.
    The loss gradient remains exact; only the output metric factor is sketched. -/
def stepCrossEntropySampledFisher
    {Params : Type} [TensorStruct Params] [FloatingTensorStruct Params] [FloatingTensorStructZip Params]
    {batch seq vocab : Nat}
    (params : Params)
    (forward : Params → IO (Tensor { shape := #[batch, seq, vocab], dtype := .Float32, device := device }))
    (targets : Indices #[batch, seq] vocab device)
    (hTokens : 0 < batch * seq)
    (hVocab : 0 < vocab)
    (probeCount : Nat)
    (lr : Float)
    (gradClip : Float := 0.0)
    : IO (StepResult (device := device) Params #[batch, seq, vocab]) := do
  let (paramsReq, predictionReq, lossT, outputCotangent) ←
    prepareCrossEntropyStep params forward targets hTokens
  let mass := TensorStruct.map Tensor.onesLike params
  let rows ← sampledFisherCotangentRows predictionReq probeCount hVocab
  let gradient0 ← paramVjpFromPrepared predictionReq paramsReq outputCotangent (probeCount != 0)
  let gradient := if gradClip > 0.0 then clipScale gradient0 gradClip else gradient0
  let factor ←
    sampledFisherTreeFactor
      (rank := probeCount)
      predictionReq paramsReq rows
  let result ←
    finalizePreparedStepWithTreeFactor
      (rank := probeCount)
      params predictionReq mass factor gradient lr
  pure { result with loss := Tensor.item lossT }

end Tyr.Optim.RiemannianTreeSGD
