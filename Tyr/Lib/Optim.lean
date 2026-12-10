import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive

/-!
# Tyr.Lib.Optim

`Tyr.Lib.Optim` implements composable Optax-style gradient transformations for Tyr.
Optimizers are modeled as explicit state transitions over tensor structures, enabling
flexible composition and reusable update logic.

## Major Components

- `GradientTransformation`: `(params, grads, state) -> (updates, newState)`.
- Core optimizer states (`ScaleByAdamState`, `TraceState`); stateless transforms use `Unit`.
- Primitive transforms (`scale`, `scale_by_adam`, `add_decayed_weights`, `trace`).
- Composition (`chain`) and built-in optimizers (`adamw`, `sgd`, `sgd_momentum`).
- Update application helpers (`apply_updates`, `step`).

## Scope

This module defines optimizer math/state mechanics.
Schedulers, distributed wrappers, and training-loop policy are layered above it.
-/

namespace Tyr.Optim

open Tyr

/-! ## Core Types

Stateless transformations use `Unit` as their state; `chain` pairs the states of
its two transformations as `S1 × S2`.
-/

/-- Adam state: step count + first/second moments -/
structure ScaleByAdamState (α : Type) where
  count : Nat
  mu : α      -- First moment (mean of gradients)
  nu : α      -- Second moment (mean of squared gradients)

/-- Trace state for momentum -/
structure TraceState (α : Type) where
  trace : α

instance [TensorStruct α] : TensorStruct (ScaleByAdamState α) where
  map f s := { count := s.count, mu := TensorStruct.map f s.mu, nu := TensorStruct.map f s.nu }
  mapM f s := do
    let mu' ← TensorStruct.mapM f s.mu
    let nu' ← TensorStruct.mapM f s.nu
    pure { count := s.count, mu := mu', nu := nu' }
  fold f acc s :=
    let acc' := TensorStruct.fold f acc s.mu
    TensorStruct.fold f acc' s.nu
  mapAtM f role path s := do
    let mu' ← TensorStruct.mapAtM f role (path.push "mu") s.mu
    let nu' ← TensorStruct.mapAtM f role (path.push "nu") s.nu
    pure { count := s.count, mu := mu', nu := nu' }
  foldAt f role path acc s :=
    let acc' := TensorStruct.foldAt f role (path.push "mu") acc s.mu
    TensorStruct.foldAt f role (path.push "nu") acc' s.nu

instance [TensorStruct α] : TensorStruct (TraceState α) where
  map f s := { trace := TensorStruct.map f s.trace }
  mapM f s := do
    let trace' ← TensorStruct.mapM f s.trace
    pure { trace := trace' }
  fold f acc s := TensorStruct.fold f acc s.trace
  mapAtM f role path s := do
    pure { trace := ← TensorStruct.mapAtM f role (path.push "trace") s.trace }
  foldAt f role path acc s := TensorStruct.foldAt f role (path.push "trace") acc s.trace

derive_tensor_struct_for ScaleByAdamState
derive_tensor_struct_for TraceState

/-! ## Gradient Transformation

A gradient transformation consists of:
- `init`: Create initial optimizer state from model structure
- `update`: Transform gradients, return (updates, new_state)

Unlike traditional optimizers, `update` returns transformed gradients,
not updated parameters. This enables composition.
-/

/-- A gradient transformation with state type S -/
structure GradientTransformation (α : Type) (S : Type) where
  /-- Initialize optimizer state from model structure -/
  init : α → S
  /-- Transform gradients: (params, grads, state) → (updates, new_state) -/
  update : α → α → S → (α × S)

/-! ## Basic Transformations -/

/-- Scale gradients by a constant factor -/
def scale [TensorStruct α] [FloatingTensorStruct α] (stepSize : Float) : GradientTransformation α Unit where
  init _ := ()
  update _params grads state :=
    (FloatingTensorStruct.map (fun t => Tensor.mulScalar t stepSize) grads, state)

/-- Scale by Adam: EMA of gradients and squared gradients with bias correction -/
def scale_by_adam [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (b1 : Float := 0.9) (b2 : Float := 0.999) (eps : Float := 1e-8)
    : GradientTransformation α (ScaleByAdamState α) where
  init model := {
    count := 0
    -- Use zeros_like to create state tensors on same device as model
    mu := TensorStruct.map Tensor.zerosLike model
    nu := TensorStruct.map Tensor.zerosLike model
  }
  update _params grads state :=
    let count := state.count + 1
    -- Update biased first moment estimate: mu = b1 * mu + (1 - b1) * g
    let mu := FloatingTensorStruct.zipWith (fun m g =>
      let g_d := Tensor.detach g
      Tensor.add (Tensor.mulScalar m b1) (Tensor.mulScalar g_d (1.0 - b1))
    ) state.mu grads
    -- Update biased second moment estimate: nu = b2 * nu + (1 - b2) * g^2
    let nu := FloatingTensorStruct.zipWith (fun v g =>
      let g_d := Tensor.detach g
      Tensor.add (Tensor.mulScalar v b2) (Tensor.mulScalar (Tensor.mul g_d g_d) (1.0 - b2))
    ) state.nu grads
    -- Bias correction
    let bc1 := 1.0 - Float.pow b1 count.toFloat
    let bc2 := 1.0 - Float.pow b2 count.toFloat
    -- Compute updates: mu_hat / (sqrt(nu_hat) + eps)
    let updates := FloatingTensorStruct.zipWith (fun m v =>
      let m_hat : Tensor _ := by simpa using Tensor.divScalar m bc1
      let v_hat : Tensor _ := by simpa using Tensor.divScalar v bc2
      by simpa using Tensor.div m_hat (Tensor.addScalar (Tensor.sqrt v_hat) eps)
    ) mu nu
    (updates, { count, mu, nu })

/-- Add weight decay to gradients: g' = g + decay * p -/
def add_decayed_weights [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (decay : Float) : GradientTransformation α Unit where
  init _ := ()
  update params grads state :=
    let updates := FloatingTensorStruct.zipWith (fun p g =>
      let p_d := Tensor.detach p
      Tensor.add g (Tensor.mulScalar p_d decay)
    ) params grads
    (updates, state)

/-- Accumulate momentum trace: trace = decay * trace + g -/
def trace [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (decay : Float) : GradientTransformation α (TraceState α) where
  init model := { trace := TensorStruct.map Tensor.zerosLike model }
  update _params grads state :=
    let new_trace := FloatingTensorStruct.zipWith (fun t g =>
      Tensor.add (Tensor.mulScalar t decay) g
    ) state.trace grads
    (new_trace, { trace := new_trace })

/-! ## Composition -/

/-- Chain two gradient transformations: apply t1 then t2 -/
def chain [TensorStruct α] (t1 : GradientTransformation α S1) (t2 : GradientTransformation α S2)
    : GradientTransformation α (S1 × S2) where
  init model := (t1.init model, t2.init model)
  update params grads state :=
    let (updates1, newState1) := t1.update params grads state.fst
    let (updates2, newState2) := t2.update params updates1 state.snd
    (updates2, (newState1, newState2))

/-! ## High-Level Optimizers -/

/-- AdamW optimizer state type -/
abbrev AdamWState (α : Type) := ScaleByAdamState α × Unit × Unit

/-- AdamW optimizer: Adam + decoupled weight decay

    Equivalent to: scale_by_adam → add_decayed_weights → scale(-lr)
-/
def adamw [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (lr : Float := 1e-3) (b1 : Float := 0.9) (b2 : Float := 0.999)
    (eps : Float := 1e-8) (weight_decay : Float := 0.01) : GradientTransformation α (AdamWState α) :=
  chain (scale_by_adam b1 b2 eps)
    (chain (add_decayed_weights weight_decay)
           (scale (-lr)))

/-- SGD state type (with optional momentum) -/
abbrev SGDState (α : Type) := TraceState α × Unit

/-- SGD with momentum -/
def sgd_momentum [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (lr : Float) (momentum : Float := 0.9)
    : GradientTransformation α (SGDState α) :=
  chain (trace momentum) (scale (-lr))

/-- Simple SGD (no momentum) -/
def sgd [TensorStruct α] [FloatingTensorStruct α] (lr : Float) : GradientTransformation α Unit :=
  scale (-lr)

/-! ## Applying Updates -/

/-- Apply gradient updates to parameters: p' = p + updates

    Handles detaching and re-enabling requires_grad for training. -/
def apply_updates [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (params : α) (updates : α) : IO α :=
  let updated := FloatingTensorStruct.zipWith (fun p u =>
    let p_d := Tensor.detach p
    Tensor.add p_d u
  ) params updates
  TensorStruct.mapM Tensor.parameter updated

/-- Full optimizer step: transform gradients and apply to parameters

    Returns (new_params, new_state) -/
def step [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (opt : GradientTransformation α S) (params grads : α) (state : S)
    : IO (α × S) := do
  let (updates, newState) := opt.update params grads state
  let params ← apply_updates params updates
  pure (params, newState)

/-! ## Schedule-Based Scaling

Optax-style schedule integration: schedules are `Nat → Float` functions that compose
into gradient transformation chains via `scale_by_schedule`.
-/

/-- A schedule maps a step count to a scalar value (e.g., learning rate). -/
abbrev Schedule := Nat → Float

/-- State for schedule-based scaling (tracks step count). -/
structure ScaleByScheduleState where
  count : Nat
  deriving TensorStruct

/-- Scale updates by a step-dependent schedule.

    At each step, multiplies all updates by `schedule(count)` and increments
    the internal counter. This is the primary mechanism for integrating
    learning rate schedules into optimizer chains.

    Example: `chain (scale_by_adam) (chain (scale_by_schedule mySchedule) (scale (-1.0)))` -/
def scale_by_schedule [TensorStruct α] [FloatingTensorStruct α] (schedule : Schedule)
    : GradientTransformation α ScaleByScheduleState where
  init _ := { count := 0 }
  update _params grads state :=
    let s := schedule state.count
    let updates := FloatingTensorStruct.map (fun t => Tensor.mulScalar t s) grads
    (updates, { count := state.count + 1 })

/-! ## Schedule-Aware High-Level Optimizers -/

/-- AdamW state type with schedule -/
abbrev AdamWScheduleState (α : Type) :=
  ScaleByAdamState α × Unit × ScaleByScheduleState × Unit

/-- AdamW with a learning rate schedule.

    Equivalent to: scale_by_adam → add_decayed_weights → scale_by_schedule(lr_schedule) → scale(-1)

    The schedule receives the optimizer's internal step count and should return
    the learning rate for that step. -/
def adamw_schedule [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (lr_schedule : Schedule)
    (b1 : Float := 0.9) (b2 : Float := 0.999) (eps : Float := 1e-8)
    (weight_decay : Float := 0.01) : GradientTransformation α (AdamWScheduleState α) :=
  chain (scale_by_adam b1 b2 eps)
    (chain (add_decayed_weights weight_decay)
      (chain (scale_by_schedule lr_schedule)
             (scale (-1.0))))

/-- SGD state type with schedule -/
abbrev SGDScheduleState (α : Type) :=
  TraceState α × ScaleByScheduleState × Unit

/-- SGD with momentum and a learning rate schedule. -/
def sgd_momentum_schedule [TensorStruct α] [FloatingTensorStruct α] [FloatingTensorStructZip α] (lr_schedule : Schedule) (momentum : Float := 0.9)
    : GradientTransformation α (SGDScheduleState α) :=
  chain (trace momentum)
    (chain (scale_by_schedule lr_schedule)
           (scale (-1.0)))

/-- SGD (no momentum) with a learning rate schedule. -/
def sgd_schedule [TensorStruct α] [FloatingTensorStruct α] (lr_schedule : Schedule)
    : GradientTransformation α (ScaleByScheduleState × Unit) :=
  chain (scale_by_schedule lr_schedule) (scale (-1.0))

/-! ## Gradient Clipping (TODO)

def clip_by_global_norm [TensorStruct α] [FloatingTensorStruct α] (max_norm : Float) : GradientTransformation α Unit
def clip_by_value [TensorStruct α] [FloatingTensorStruct α] (min_val max_val : Float) : GradientTransformation α Unit
-/

end Tyr.Optim
