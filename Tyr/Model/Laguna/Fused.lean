/-
  Tyr/Model/Laguna/Fused.lean

  Fused NVFP4 MoE expert forward (CUDA-only), bound to the
  `lean_torch_laguna_moe_fp4_forward` CUDA kernel in
  `cc/src/tyr_laguna_moe.cu`.

  The op computes the routed expert sum for a batch of (token, slot) pairs
  directly from the NVFP4-packed expert banks, without materializing BF16
  weights:

    routed[t] = Σ_p w[t,p] · expert_{idx[t,p]}(x[t])
    expert_e(x) = down( silu(gate x) * up x )

  It returns only the routed sum (`[tokens, hidden]`, BF16); scaling and the
  shared expert are the caller's. The banks are `NVFP4.Bank`s: gate and up
  `[E, moeInt, hidden]`, down `[E, hidden, moeInt]`.

  Backend selection is internal to the C++ operation. Decode, small prefills,
  older CUDA toolkits, and non-SM12x GPUs use the portable weight-streaming
  implementation. Eligible SM12x prefills use native block-scaled W4A4
  cuBLASLt GEMMs with exact compact expert-row batching, unless
  `nativePrefill` is false. The Lean API is
  intentionally architecture-neutral so server-Blackwell acceleration can be
  added as another backend without changing model code.

  Its arguments' types carry every precondition: BF16 activations and weights,
  Int64 expert ids below the bank size, the bank dtypes and shapes, a CUDA
  device, `hidden` and `moeInt` multiples of 32, and `1 ≤ tokens * k ≤ 65535`.
  The kernel re-checks them as backstops.
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices
import Tyr.Core.FFI.Laguna
import Tyr.Core.Quantization.NVFP4

namespace Tyr.Laguna

open Tyr.Quantization

variable {device : Device}
/-- Whether `device` is a CUDA device, which the fused kernel requires. -/
def onCuda (device : Device) : Bool :=
  match device.val with
  | .CUDA _ => true
  | _ => false

/-- The routed-expert sum `Σ_p w[t,p] · expert_{idx[t,p]}(x[t])` in BF16, with
`expert_e(x) = down(silu(gate x) * up x)` from NVFP4-packed banks. -/
def lagunaMoeFp4Forward {tokens k experts moeInt hidden : Nat}
    (x : Tensor { device := device, shape := #[tokens, hidden], dtype := .BFloat16 })
    (topIdx : Indices #[tokens, k] experts device)
    (topW : Tensor { device := device, shape := #[tokens, k], dtype := .BFloat16 })
    (gate up : NVFP4.Bank (device := device) experts moeInt hidden)
    (down : NVFP4.Bank (device := device) experts hidden moeInt)
    (_cuda : onCuda device = true) (_dims : 32 ∣ hidden ∧ 32 ∣ moeInt) (_experts : 0 < experts)
    (_pairs : 0 < tokens * k ∧ tokens * k ≤ 65535) (nativePrefill : Bool := true) :
    Tensor { device := device, shape := #[tokens, hidden], dtype := .BFloat16 } :=
  Tensor.ofRaw! (RawTensor.lagunaMoeFp4Forward! x.raw topIdx.toTensor.raw topW.raw
    gate.packed.raw gate.scale.raw gate.global.raw
    up.packed.raw up.scale.raw up.global.raw
    down.packed.raw down.scale.raw down.global.raw
    experts moeInt hidden nativePrefill)

end Tyr.Laguna
