/-
  Tyr/Lib/Optim/Modular/Norm.lean

  Modular norm typeclass for neural network weight spaces.

  Based on "Scalable Optimization in the Modular Norm" (NeurIPS 2024).
  https://arxiv.org/abs/2405.14813

  The modular norm is defined recursively on the weight space of any neural
  network architecture. Key properties:
  - Learning rates transfer across width and depth
  - Gradient Lipschitz constants follow a simple recursive formula
  - Normalized updates prevent unstable activation changes
-/
import Tyr.Core.TensorStruct

namespace Tyr.Optim.Modular

open Tyr (TensorStruct)

/-! ## Modular Norm Typeclass

The modular norm provides a principled way to measure and normalize weight updates.
For atomic modules:
- Linear: spectral norm (largest singular value)
- Embedding: max row norm
- Bias/Scale: ℓ₂ norm

For composed modules, norms combine via recursive formulas involving:
- ν (nu): input sensitivity bound ||∂f/∂x||
- μ (mu): weight sensitivity bound ||∂f/∂w||
-/

/-- A module with a defined norm on its weight space.

    The modular norm enables scale-invariant optimization where learning rates
    transfer across network width and depth.

    Mathematical properties:
    - `norm w` measures the "size" of weights in the modular norm
    - `nu` bounds the Lipschitz constant w.r.t. inputs
    - `mu` bounds the Lipschitz constant w.r.t. weights

    A norm computed from a factorization that does not converge is an error. -/
class NormedModule (M : Type) where
  /-- Modular norm on weight space: ||w||_M -/
  norm : M → Except String Float

  /-- Input sensitivity: ||∂f/∂x|| ≤ ν.
      For linear layers, this equals the spectral norm. -/
  nu : M → Except String Float

  /-- Weight sensitivity: ||∂f/∂w|| ≤ μ.
      For normalized modules, this is typically 1. -/
  mu : M → Except String Float

  /-- Normalize weights to unit modular norm: w / ||w||_M -/
  normalize : M → Except String M

/-- A normed module whose gradients have the type of its weights, with the
    dual norm that measures them. -/
class DualNormedModule (M : Type) extends NormedModule M where
  /-- Dual norm for gradients: ||g||_M*.
      For spectral norm, the dual is the nuclear norm. -/
  dualNorm : M → Except String Float

  /-- Normalize in dual norm (for gradient updates).
      This "saturates" the norm constraint for optimal descent. -/
  normalizeDual : M → M

namespace NormedModule

/-- Check if module is well-normed (norm ≤ 1) -/
def isWellNormed [NormedModule M] (m : M) : Except String Bool := do
  pure ((← norm m) ≤ 1.0)

/-- Lipschitz constant for the full module.
    This is the product ν · μ for the composed network. -/
def lipschitzConstant [NormedModule M] (m : M) : Except String Float := do
  pure ((← nu m) * (← mu m))

/-- Scale weights by a constant factor -/
def scale [NormedModule M] [Tyr.FloatingTensorStruct M] (s : Float) (m : M) : M :=
  Tyr.FloatingTensorStruct.map (fun t => Tyr.Tensor.mulScalar t s) m

/-- Normalize a gradient update and apply with learning rate.
    Δw = -lr · normalizeDual(grad)
    This is the core of modular optimization. -/
def normalizedUpdate [DualNormedModule M] [Tyr.FloatingTensorStruct M] (lr : Float) (grad : M) : M :=
  scale (-lr) (DualNormedModule.normalizeDual grad)

end NormedModule

/-! ## Trivial Instances -/

/-- Float is a trivial 0-dimensional normed module. -/
instance : DualNormedModule Float where
  norm x := pure (Float.abs x)
  dualNorm x := pure (Float.abs x)
  nu _ := pure 1.0
  mu _ := pure 1.0
  normalize x := pure (if x == 0.0 then 0.0 else x / Float.abs x)
  normalizeDual x := if x == 0.0 then 0.0 else x / Float.abs x

/-- Static values have trivial zero norm (they don't contribute to optimization) -/
instance : DualNormedModule (Tyr.Static α) where
  norm _ := pure 0.0
  dualNorm _ := pure 0.0
  nu _ := pure 1.0  -- Identity for composition
  mu _ := pure 0.0  -- No contribution
  normalize s := pure s
  normalizeDual s := s

end Tyr.Optim.Modular
