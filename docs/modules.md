# Neural network modules

## Purpose and when to use

`Tyr/Lib/Module/` is the layer library: shape-indexed structures (`Linear`, `LayerNorm`, `RMSNorm`) whose parameters live in the `TensorStruct` tree, plus the `deriving TensorStruct` handler that makes your own model structures traversable. `Tyr/Lib/Optim/Modular/` is an optimization-theory layer on top: it implements the modular-norm framework from "Scalable Optimization in the Modular Norm" (NeurIPS 2024, arXiv:2405.14813), manifold-constrained linear layers (Stiefel/Grassmann/Orthogonal/Hyperbolic), low-rank metric factors with Woodbury solves, and a sensitivity-to-learning-rate budget compiler. Reach for `Tyr/Lib/Module` whenever you define a model; reach for `Tyr/Lib/Optim/Modular` when you want width/depth-robust learning rates or manifold-native updates.

## Architecture and main abstractions

Everything in `Tyr/Lib/Module/` lives in the `torch` namespace; everything in `Tyr/Lib/Optim/Modular/` lives in `Tyr.Lib.Optim.Modular`.

### Tyr/Lib/Module: layers and the Module class

`Tyr/Lib/Module/Core.lean` defines an Equinox-style typeclass:

```lean
class Module (M : Type) (In : Type) (Out : Type) where
  forward : M → In → Out
```

Parameter traversal is the separate `TensorStruct M`, which a module has when its parameters form a tree of tensors.

The concrete layers are plain structures indexed by `UInt64` dimensions, deriving `TensorStruct`; their `ToModuleDisplay` instances (widget rendering) are in `Tyr/Lib/Widget/Module.lean`:

```lean
structure Linear (in_dim out_dim : UInt64) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  weight : Tensor ⟨#[out_dim, in_dim], dtype, device⟩
  bias : Option (Tensor ⟨#[out_dim], dtype, device⟩) := none
  deriving TensorStruct, ToModuleDisplay

structure LayerNorm (dim : UInt64) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  weight : Tensor ⟨#[dim], dtype, device⟩
  bias : Tensor ⟨#[dim], dtype, device⟩
  eps : Static Float := ⟨1e-5⟩
  deriving TensorStruct, ToModuleDisplay

structure RMSNorm (dim : UInt64) (dtype : DType := .Float32)
    (device : Device := .CPU) where
  weight : Tensor ⟨#[dim], dtype, device⟩
  eps : Static Float := ⟨1e-6⟩
  deriving TensorStruct, ToModuleDisplay
```

`Linear.init` uses Kaiming/He initialization (`std = sqrt(2 / in_dim)`) and marks every parameter as a trainable autograd leaf (`Linear.lean`); `LayerNorm.init` / `RMSNorm.init` do the same with ones/zeros. All three trainable initializers return `IO` so repeated equal initializations receive independent gradient identities. Each layer exposes explicit `forwardNd` functions plus `Module` instances for the common arities (see the API table below).

### Deriving parameter-tree instances

`Tyr/Core/TensorStruct/Derive.lean` registers the deriving handler:

- `deriving TensorStruct` — generates field-wise `map` / `mapM` / `fold` for a structure, and `zipWith` (`TensorStructZip`) for any leaf predicate whose field types all have one. Every field type must already have a `TensorStruct` instance; `Tyr/Core/TensorStruct.lean` provides them for `Tensor σ`, `Option α`, `Array α`, `List α`, `Vector α n`, `Static α`, `Frozen σ` and pairs `α × β`. Parametric structures (shape or type parameters) are supported.
- The handler also generates the traversal with roles and paths (`mapAtM`, `foldAt`), which names every leaf for checkpoints.
- It accepts inductive types with several constructors, for which it generates `TensorStruct` only.

### Tyr/Lib/Optim/Modular: normed modules and budgets

The core abstraction is `NormedModule` (`Tyr/Lib/Optim/Modular/Norm.lean`):

```lean
class NormedModule (M : Type) where
  norm : M → Except String Float      -- modular norm on weights, ‖w‖_M
  nu : M → Except String Float        -- input sensitivity bound ‖∂f/∂x‖
  mu : M → Except String Float        -- weight sensitivity bound ‖∂f/∂w‖
  normalize : M → Except String M     -- scale to unit modular norm

class DualNormedModule (M : Type) extends NormedModule M where
  dualNorm : M → Except String Float  -- dual norm for gradients, ‖g‖_M*
  normalizeDual : M → M               -- normalize in the dual norm (for updates)
```

`DualNormedModule` is for modules whose gradients have the type of their weights. A layer whose weight is a manifold point is only a `NormedModule`.

A norm computed from a singular value decomposition that does not converge is an error.

Derived helpers in the same namespace: `isWellNormed`, `lipschitzConstant` (`ν · μ`), `scale`, and `normalizedUpdate lr grad` — the core modular update step `-lr · normalizeDual grad` (`Norm.lean`).

Atomic instances (`Tyr/Lib/Optim/Modular/Atomic.lean`): `Linear` uses the spectral norm on the weight (dual: nuclear norm), `LayerNorm` uses joint ℓ₂ of `(γ, β)`, and a locally-defined `Embedding vocabSize dim` (`Atomic.lean`) uses the max row norm. Trivial instances exist for `Float` and `Static α` (`Norm.lean`).

Composition is recursive (`Tyr/Lib/Optim/Modular/Compose.lean`):

- `structure Sequential (M₁ M₂ : Type) where first second` (`Compose.lean`) marks M₂-after-M₁ composition. Its norm is `max(ν₂·‖w₁‖, ‖w₂‖)`, sensitivities multiply (`ν = ν₁·ν₂`), and `μ = max(μ₁·ν₂, μ₂)` — the paper's formulas (`Compose.lean`).
- The plain product `M₁ × M₂` is parallel composition with ℓ₂ norm combination and `max` sensitivity (`Compose.lean`).
- `Array M` and `Vector M n` aggregate norms by ℓ₂ but multiply `nu` across elements (`Compose.lean`) — sequential sensitivity with parallel norm, which the file header itself flags as a mixture.

The budget compiler (`Tyr/Lib/Optim/Modular/Budget.lean`) turns sensitivities into per-layer learning-rate multipliers:

```lean
structure BudgetConfig where
  epsilon : Float := 1e-6
  minMultiplier : Float := 1e-3
  maxMultiplier : Float := 1e3
  globalScale : Float := 1.0

-- For layer i of a sequential stack: sensitivity = μᵢ · Π_{j>i} νⱼ,
-- multiplier = clamp(globalScale / sensitivity)
def sequentialDownstreamScales [NormedModule M]
    (cfg : BudgetConfig) (modules : Array M) : Except String (Array Float)

def budgetedSequentialLRs [NormedModule M]
    (cfg : BudgetConfig) (baseLR : Float) (modules : Array M) : Except String (Array Float)
```

`GroupBudget` (`Budget.lean`) holds per-family multipliers (`matrix`, `embedding`, `lmHead`, `scalar`) with `ofSensitivities` and `applyToBaseLR`.

### Manifold-constrained layers

`Tyr/Lib/Module/Manifold.lean` lets a linear layer's weight *live on* a matrix manifold instead of being projected after the fact. The carrier interfaces are:

```lean
class MatrixManifoldCarrier (M : UInt64 → UInt64 → Type)
    (device : outParam Device) where
  /-- Project an ambient matrix to the manifold, given a legality witness. -/
  project : {m n : UInt64} → MatrixShapeOK m n → AmbientMatrix (device := device) m n → M m n
  /-- Convert manifold value to its ambient matrix representation. -/
  toMatrix : {m n : UInt64} → M m n → AmbientMatrix (device := device) m n
  /-- The point with the given matrix, unchanged, if it is on the manifold within `tolerance`. -/
  ofMatrix? : {m n : UInt64} → MatrixShapeOK m n → AmbientMatrix (device := device) m n → (tolerance : Float) → Except String (M m n)
  /-- The same point with its matrix as an independent autograd leaf. -/
  parameter : {m n : UInt64} → M m n → IO (M m n)
  /-- Re-project onto the manifold, reusing an existing value's witnesses. -/
  projectLike : {m n : UInt64} → M m n → AmbientMatrix (device := device) m n → M m n
```

The geometry-aware step is a separate class, `MatrixManifoldStep` with the one field `dualMapStep`, in `Tyr/Lib/Optim/Modular/Manifold.lean` together with `applyDualMapUpdate`, `ManifoldUpdatable` and the `NormedModule` instances.

`MatrixShapeOK m n` is the explicit proof that the ambient matrix has at least
as many rows as columns. Projection takes this proof directly; `projectLike`
reuses the witnesses of an existing value. Ambient matrices/vectors are indexed
Float32 tensors. Carrier instances support Stiefel, Grassmann, and orthogonal
matrices, with a separate vector-carrier interface for hyperbolic parameters.
The layer types:

```lean
variable {device : Device}

structure ManifoldLinear (M : UInt64 → UInt64 → Type)
    (in_dim out_dim : UInt64) where
  weight : M out_dim in_dim
  bias : Option (Tensor { shape := #[out_dim], dtype := .Float32, device := device }) := none

structure ManifoldVectorParam (V : UInt64 → Type) [VectorManifoldCarrier V device] (n : UInt64) where
  value : V n
```

`ManifoldLinear.init` projects random weights onto the manifold and re-wraps them as trainable leaves; `forward2d` runs through `toMatrix`; `applyDualMapUpdate` takes a geometry-aware `dualMapStep` on the weight and a plain Euclidean step on the bias (`Manifold.lean`). Aliases: `StiefelLinear`, `GrassmannLinear`, `OrthogonalLinear dim` (square), `HyperbolicVector n` (`Manifold.lean`). `ManifoldLinear.save` / `load` and `ManifoldVectorParam.save` / `load` (`Tyr/Lib/Checkpoint/Manifold.lean`) store a layer as plain tensors and admit a stored weight as a point only if it is on the manifold within a tolerance the caller states. Both types have `NormedModule` instances (spectral-norm based, like `Linear`). Neither is a `TensorStruct` while its leaf is a manifold point; `ManifoldLinear.toAmbient` gives the same tensors as `AmbientLinear`, the `ManifoldLinear` over plain matrices that is a `TensorStruct` and holds gradients and optimizer state.

`ManifoldUpdatable` (`Tyr/Lib/Optim/Modular/Manifold.lean`) is a composable update interface — `Cotangent : P → Type` plus `applyUpdate : (p : P) → Cotangent p → Float → IO P` — with instances for both manifold types, pairs, and `Sequential`, so tree-shaped parameter structures get geometry-aware steps via `ManifoldUpdatable.step`. `applyMatrixBudgetFromModules` (`Tyr/Lib/Optim/DualOptimizer.lean`) compiles modular sensitivities of a module array into the `matrix` budget multiplier of a `Tyr.Optim.DualOptimizer.Config` and sets `useModularBudget := true`.

### Metric factors and the Riemannian recursion

`Tyr/Lib/Optim/Modular/MetricFactor.lean` provides the linear algebra for low-rank pullback metrics:

- `MetricFactor rank dim` (default Float32 and CPU placement) wraps `matrix : Tensor { shape := #[rank, dim], dtype := .Float32, device := .CPU }`, a factor `K` of the PSD metric `KᵀK`.
- `DiagonalMass dim` with the same defaults wraps `diag : Tensor { shape := #[dim], dtype := .Float32, device := .CPU }` (`ones`, `ofScalar`, `toMatrix`, `invDiag`, `apply`, `applyInv`).
- Operations: `pullback` along a Jacobian, `gram` (`KᵀK`), `denseMetric D K = D + KᵀK`, `apply` / `applyTranspose` / `applyRegularized`, and `solveWoodbury? D K g` solving `(D + KᵀK)x = g` via the Woodbury identity with inner matrix `I + K D⁻¹ Kᵀ`, returning a singular inner matrix as an error (`MetricFactor.lean`).

`Tyr/Lib/Optim/Modular/RiemannianModule.lean` turns a leaf module into a tape-based, locally-linearizable unit for recursive metric-factor propagation:

```lean
class RiemannianModule (M : Type) (inDim outDim : UInt64)
    (device : outParam Device) where
  paramDim : UInt64
  Tape : Type
  forwardWithTape : M → Tensor { shape := #[inDim], dtype := .Float32, device := device } → Tensor { shape := #[outDim], dtype := .Float32, device := device } × Tape
  localLinearization : M → Tape → LocalLinearization (device := device) inDim paramDim outDim
  paramMass : M → DiagonalMass paramDim .Float32 device
  applyAmbientUpdate : M → Tensor { shape := #[paramDim], dtype := .Float32, device := device } → Float → IO M
```

`LocalLinearization` (`RiemannianModule.lean`) bundles operator-form Jacobians (`applyA`, `applyAT`, `applyB`, `applyBT`) with `LocalLinearization.materializeA` / `materializeB` helpers for tests and factor pullbacks via row-wise adjoints. Instances exist for `Tyr.Module.Linear` (parameter dim `out·in + out`, tape = input vector) and `ManifoldLinear` (ambient update re-projects onto the manifold). `backwardLeafStep` performs one layer's metric solve + update + factor/cotangent propagation and returns `LayerStepDiagnostics` (gradient/update/residual norms, inner condition estimate); `sequentialForwardWithTape` / `sequentialBackwardMetricStep` handle two-layer `Sequential` compositions. These are the building blocks consumed by `Tyr.Lib.Optim.RiemannianSGD`.

## Key APIs

Built-in layers (all in namespace `torch`):

| Layer | Init | Forward functions | `Module` instances |
|---|---|---|---|
| `Linear in_dim out_dim` | `Linear.init (in_dim out_dim) (withBias := true) : IO (Linear in_dim out_dim)` | `forward2d : Tensor { shape := #[b,i], dtype := .Float32, device := .CPU } → Tensor { shape := #[b,o], dtype := .Float32, device := .CPU }`, `forward3d : Tensor { shape := #[b,s,i], dtype := .Float32, device := .CPU } → Tensor { shape := #[b,s,o], dtype := .Float32, device := .CPU }` | 2D and 3D |
| `LayerNorm dim` | `LayerNorm.init (dim) (eps := 1e-5)`, `LayerNorm.initNoAffine` | `forward3d : Tensor { shape := #[b,s,d], dtype := .Float32, device := .CPU } → Tensor { shape := #[b,s,d], dtype := .Float32, device := .CPU }` | 3D only |
| `RMSNorm dim` | `RMSNorm.init (dim) (eps := 1e-6)` | `forward2d`, `forward3d`, `forward4d`, `forward5d` | 2D and 3D |

Note: `RMSNorm.forward5d` (`RMSNorm.lean`) is misnamed — it is a 4D forward on the attention layout `[batch, n_head, seq, head_dim]`; `forward4d` uses `[batch, seq, n_head, head_dim]`. Neither 4D variant has a `Module` instance.

`DualNormedModule` instances and their norms (`Tyr/Lib/Optim/Modular/`):

| Instance | `norm` | `dualNorm` | `nu` |
|---|---|---|---|
| `Linear i o` | spectral ‖W‖σ (max with ‖b‖₂) | nuclear ‖W‖* + ‖b‖₂ | ‖W‖σ |
| `LayerNorm d` | ℓ₂ of (γ, β) | ℓ₂ (self-dual) | 1 |
| `Embedding v d` (in `Tyr.Lib.Optim.Modular`) | max row norm | Σ row norms | max row norm |
| `Sequential M₁ M₂` | `max(ν₂·n₁, n₂)` | `ν₂·d₁ + d₂` | `ν₁ · ν₂` |
| `M₁ × M₂` | `√(n₁² + n₂²)` | `√(d₁² + d₂²)` | `max(ν₁, ν₂)` |
| `Array M`, `Vector M n` | ℓ₂ over elements | ℓ₂ over elements | `Π νᵢ` |

Caveat: `normalizeDual` for `Linear` uses Frobenius normalization as an approximation of the true nuclear-norm dual projection — the code says so only in a comment (`Atomic.lean`).

Budget and manifold entry points:

```lean
-- Tyr/Lib/Optim/Modular/Budget.lean
def multiplierFromSensitivity (cfg : BudgetConfig) (sensitivity : Float) : Float
def applyBudget (baseLR multiplier : Float) : Float
def GroupBudget.ofSensitivities (cfg : BudgetConfig)
    (matrix embedding lmHead scalar : Float) : GroupBudget

-- Tyr/Lib/Module/Manifold.lean
variable {device : Device}

def ManifoldLinear.init [MatrixManifoldCarrier M device] (in_dim out_dim : UInt64)
    (withBias : Bool := true) (h : MatrixShapeOK out_dim in_dim := by decide)
    : IO (ManifoldLinear (device := device) M in_dim out_dim)
def ManifoldLinear.applyDualMapUpdate [MatrixManifoldCarrier M device] {in_dim out_dim : UInt64}
    (lin : ManifoldLinear (device := device) M in_dim out_dim)
    (weightGrad : Tensor { shape := #[out_dim, in_dim], dtype := .Float32, device := device }) (biasGrad? : Option (Tensor { shape := #[out_dim], dtype := .Float32, device := device }))
    (lr : Float) : IO (ManifoldLinear (device := device) M in_dim out_dim)
def ManifoldUpdatable.step [ManifoldUpdatable P]
    (params : P) (grad : ManifoldUpdatable.Cotangent params) (lr : Float) : IO P
def applyMatrixBudgetFromModules [NormedModule M]
    (optCfg : Tyr.Optim.DualOptimizer.Config)
    (budgetCfg : BudgetConfig := {}) (modules : Array M)
    : Except String Tyr.Optim.DualOptimizer.Config
```

## Usage examples

### Model structure with derived traversal

Example:

```lean
import Tyr.Lib.Module

open Tyr

structure PolicyNet (obsDim hidden actionDim : UInt64) where
  fc1 : Linear obsDim hidden
  policyHead : Linear hidden actionDim
  valueHead : Linear hidden 1
  deriving TensorStruct

def PolicyNet.init (obsDim hidden actionDim : UInt64)
    : IO (PolicyNet obsDim hidden actionDim) := do
  let fc1 ← Linear.init obsDim hidden true
  let policyHead ← Linear.init hidden actionDim true
  let valueHead ← Linear.init hidden 1 true
  pure { fc1, policyHead, valueHead }

def PolicyNet.forward {batch obsDim hidden actionDim : UInt64}
    (net : PolicyNet obsDim hidden actionDim) (x : Tensor { shape := #[batch, obsDim], dtype := .Float32, device := .CPU })
    : Tensor { shape := #[batch, actionDim], dtype := .Float32, device := .CPU } × Tensor { shape := #[batch, 1], dtype := .Float32, device := .CPU } :=
  let h := Tensor.relu (Linear.forward2d net.fc1 x)
  (Linear.forward2d net.policyHead h, Linear.forward2d net.valueHead h)
```

With `deriving TensorStruct`, generic tree operations (`TensorStruct.map` for detach/scale, `mapM` for initialization, `FloatingTensorStruct.zipWith` for gradient accumulation, `fold` for counting) work on `PolicyNet` without further boilerplate. Larger models nest freely — `Examples/GPT/GPT.lean` derives `TensorStruct` for a `GPTParams` structure containing a `Vector` of block structures.

### Modular norms and LR budgets

Reconstructed example (from `tests/Tests/TestModularNorm.lean` and `tests/Tests/TestModularManifold.lean`):

```lean
import Tyr.Lib.Optim.Modular

open Tyr Tyr.Optim.Modular

-- Sequential composition: norms and sensitivities combine by the paper's formulas
let l1 ← Linear.init 10 20
let l2 ← Linear.init 20 5
let net : Sequential (Linear 10 20) (Linear 20 5) := ⟨l1, l2⟩
let n ← IO.ofExcept (NormedModule.norm net)  -- max(ν₂·‖l1‖, ‖l2‖)
let ν ← IO.ofExcept (NormedModule.nu net)    -- ν₁ · ν₂

-- Compile per-layer LR multipliers from modular sensitivities
let scales ← IO.ofExcept (sequentialDownstreamScales ({} : BudgetConfig) #[net])

-- Inject the budget into the dual-optimizer config
let baseCfg : Tyr.Optim.DualOptimizer.Config := {}
let cfg' := applyMatrixBudgetFromModules baseCfg {} #[net]
-- cfg'.useModularBudget == true, cfg'.budget.matrix is the compiled multiplier
```

### Manifold-constrained linear layer

Reconstructed example (from `tests/Tests/TestModularManifold.lean`):

```lean
import Tyr.Lib.Optim.Modular
import Tyr.Lib.Manifolds

open Tyr Tyr.Optim.Modular

def manifoldStepExample : IO Unit := do
  let layer ← ManifoldLinear.init (M := Tyr.Manifolds.Stiefel) 8 16 true
  let gW ← Tensor.randn #[16, 8] false
  let gB ← Tensor.randn #[16] false
  let layer' := ManifoldLinear.applyDualMapUpdate layer gW (some gB) 0.02
  let w := MatrixManifoldCarrier.toMatrix (M := Tyr.Manifolds.Stiefel) layer'.weight
  let wtW := Tensor.mm (Tensor.transpose2d w) w
  IO.println s!"Gram shape: {wtW.runtimeShape}" -- #[8, 8], approximately identity
```

## Caveats and rough edges

- The `Module` class is thinly adopted: instances exist only for the three built-in layers. Most model code calls `Linear.forward2d`-style functions directly, as in the examples above.
- The `Tyr/Lib/Module.lean` umbrella re-exports `Core`, `Derive`, `Linear`, `LayerNorm` and `RMSNorm`.
- There is no shared `Embedding` in `Tyr/Lib/Module`; the embedding table used for modular norms is `Tyr.Optim.Modular.Embedding` and is currently only exercised by tests. Its indexed weights preserve dtype and concrete device, and `Embedding.forward` requires Int64 token tensors. The underlying typed `Tensor.embedding` and `Tensor.embedding1d` operations are also used by GPT. There is no `NormedModule` instance for `RMSNorm`.

## Related guides

- [Tensors](core/tensors.md) — `Tensor σ`, shapes, and the tensor operations used by layer forwards
- [TensorStruct](core/tensorstruct.md) — the parameter-tree class that `deriving TensorStruct` generates
- [Autodiff](autodiff.md) — autograd leaves, `requires_grad`, and gradient extraction
- [Serialization](serialization.md) — checkpointing structures derived with `Model`
- [Optimization](optimization.md) — `DualOptimizer` budgets, Muon, and the Riemannian optimizers that consume `RiemannianModule`
- [LLM model families](models/llms.md) — Qwen and other models built from these layers

Exhaustive symbol-level documentation for everything in this chapter is generated by doc-gen4 (see `docbuild/`); this guide covers the concepts and the main entry points only.
