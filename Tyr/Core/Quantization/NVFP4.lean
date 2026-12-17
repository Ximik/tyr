/-
  Tyr/Core/Quantization/NVFP4.lean

  NVFP4 dequantization (compressed-tensors `nvfp4-pack-quantized` format).

  Format (verified against the checkpoint `poolside/Laguna-S-2.1-NVFP4`):
  - `weight_packed`: U8 `[out, in/2]`, two E2M1 values per byte along dim -1;
    LOW nibble = element `2i`, HIGH nibble = element `2i+1`.
  - `weight_scale`: F8_E4M3 `[out, in/16]`, one scale per 16-element group
    along the input dim.
  - `weight_global_scale`: F32 scalar (one per expert for stacked banks).
  - Dequant: `W[i,j] = e2m1(nibble) * (scale[i, j/16].to(float32) / globalScale)`.
    E2M1: bits 0-2 index into magnitudes `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`,
    bit 3 is the sign.

  Implementation notes:
  - Nibble unpacking uses a byte-level lookup table (`e2m1LutLo`/`e2m1LutHi`,
    256 F32 entries each) plus an embedding gather, avoiding per-element bit
    math (`index_select_1d` would be the natural choice but its FFI binding is
    ABI-mismatched and segfaults; see `dequantCore`).
  - F8_E4M3 scales are cast to F32 with the libtorch `.to(kFloat32)` cast
    (`toFloat'`), which handles float8 dtypes in this vendored build.
  - The arithmetic is done in F32 in the same op order as the reference
    (`e2m1 * (scale / global)`), then converted once to the requested dtype,
    so results are bitwise-identical to a PyTorch F32 dequant followed by
    `.to(dtype)`.
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive
import Tyr.Core.TensorStruct.DeriveCast
import Tyr.Core.FFI.NVFP4

namespace Tyr.Quantization.NVFP4

variable {device : Device}
/-- E2M1 magnitude table indexed by the low 3 bits of a nibble. -/
private def e2m1Magnitudes : Vector Float 8 :=
  #v[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

/-- Decode one E2M1 nibble (bits 0-2 magnitude index, bit 3 sign). -/
private def e2m1Value (nibble : Nat) : Float :=
  let mag := e2m1Magnitudes[nibble % 8]'(Nat.mod_lt _ (by decide))
  if nibble >= 8 then -mag else mag

/-- F32 lookup table for the LOW nibble (element `2i`) of each byte. -/
private def e2m1LutLo : Tensor { device := .CPU, shape := #[256], dtype := .Float32 } :=
  (Tensor.fromFloatArray (Array.ofFn (n := 256) fun b => e2m1Value (b.val % 16))).reshape #[256] (by simp)

/-- F32 lookup table for the HIGH nibble (element `2i+1`) of each byte. -/
private def e2m1LutHi : Tensor { device := .CPU, shape := #[256], dtype := .Float32 } :=
  (Tensor.fromFloatArray (Array.ofFn (n := 256) fun b => e2m1Value (b.val / 16))).reshape #[256] (by simp)

/-- `experts` NVFP4-packed matrices `[outFeatures, inFeatures]`: two E2M1 values
per byte along the input dimension, one F8_E4M3 scale per group of 16 input
values, one F32 global scale per matrix. -/
structure Bank (experts outFeatures inFeatures : Nat) where
  packed : Tensor { device := device, shape := #[experts, outFeatures, inFeatures / 2], dtype := .UInt8 }
  scale : Tensor { device := device, shape := #[experts, outFeatures, inFeatures / 16], dtype := .Float8E4M3FN }
  global : Tensor { device := device, shape := #[experts], dtype := .Float32 }
  deriving TensorStruct

/-- `[lead, outFeatures, inFeatures]` in `dtype` from packed values, scales and
one global scale per leading slice. -/
private def dequantCore (lead outFeatures inFeatures : Nat) (h16 : 16 ∣ inFeatures)
    (packed : Tensor { device := device, shape := #[lead, outFeatures, inFeatures / 2], dtype := .UInt8 })
    (scales : Tensor { device := device, shape := #[lead, outFeatures, inFeatures / 16], dtype := .Float8E4M3FN })
    (globalB : Tensor { device := device, shape := #[lead, 1, 1, 1], dtype := .Float32 })
    (dtype : DType) [DType.RealFloating dtype] : Tensor { device := device, shape := #[lead, outFeatures, inFeatures], dtype := dtype } :=
  have h2 : 2 ∣ inFeatures := Nat.dvd_trans (by decide) h16
  let numGroups := inFeatures / 16
  let numPacked := lead * outFeatures * (inFeatures / 2)
  let lutLo := (e2m1LutLo.to device).reshape #[256, 1]
  let lutHi := (e2m1LutHi.to device).reshape #[256, 1]
  let idx := Indices.ofBytes (packed.reshape #[numPacked])
  let lo := (Tensor.embedding1d idx lutLo).reshape #[numPacked, 1]
  let hi := (Tensor.embedding1d idx lutHi).reshape #[numPacked, 1]
  let pairs := Tensor.cat lo hi 1
  let vals4 := pairs.reshape #[lead, outFeatures, numGroups, 16]
    (by simp +zetaDelta [Nat.mul_assoc, Nat.div_mul_cancel h2, Nat.div_mul_cancel h16])
  let scalesF := scales.toFloat32.reshape #[lead, outFeatures, numGroups, 1]
  -- Preserve reference rounding: divide in F32, multiply in F32, then cast once.
  let globalExpanded := Tensor.broadcastTo globalB #[lead, outFeatures, numGroups, 1]
  let scaleDiv := scalesF / globalExpanded
  let prod4 := (Tensor.broadcastTo scaleDiv #[lead, outFeatures, numGroups, 16]) * vals4
  (prod4.reshape #[lead, outFeatures, inFeatures]
    (by simp +zetaDelta [Nat.mul_assoc, Nat.div_mul_cancel h16])).castDType dtype

namespace Bank

/-- Every matrix of the bank in `dtype`. -/
def dequant {experts outFeatures inFeatures : Nat} (bank : Bank (device := device) experts outFeatures inFeatures)
    (h16 : 16 ∣ inFeatures) (dtype : DType) [DType.RealFloating dtype] :
    Tensor { device := device, shape := #[experts, outFeatures, inFeatures], dtype := dtype } :=
  dequantCore experts outFeatures inFeatures h16 bank.packed bank.scale (bank.global.reshape #[experts, 1, 1, 1])
    dtype

/-- The matrices `ids` of the bank, in that order. -/
def select {experts outFeatures inFeatures k : Nat} (bank : Bank (device := device) experts outFeatures inFeatures)
    (ids : Indices #[k] experts device) : Bank (device := device) k outFeatures inFeatures where
  packed := (Tensor.embedding1d ids (bank.packed.reshape #[experts, outFeatures * (inFeatures / 2)])).reshape
    #[k, outFeatures, inFeatures / 2]
  scale := (Tensor.embedding1d ids (bank.scale.reshape #[experts, outFeatures * (inFeatures / 16)])).reshape
    #[k, outFeatures, inFeatures / 16]
  global := (Tensor.embedding1d ids (bank.global.reshape #[experts, 1])).reshape #[k]

/-- Matrix `e` of the bank in `dtype`. -/
def dequantAt {experts outFeatures inFeatures : Nat} (bank : Bank (device := device) experts outFeatures inFeatures)
    (h16 : 16 ∣ inFeatures) (e : Fin experts) (dtype : DType) [DType.RealFloating dtype] :
    Tensor { device := device, shape := #[outFeatures, inFeatures], dtype := dtype } :=
  let one : Bank (device := device) 1 outFeatures inFeatures := {
    packed := bank.packed.slice 0 e 1
    scale := bank.scale.slice 0 e 1
    global := bank.global.slice 0 e 1 }
  (one.dequant h16 dtype).reshape #[outFeatures, inFeatures]

end Bank

/-- Gated experts as NVFP4-packed banks: gate and up `[experts, inter, hidden]`,
down `[experts, hidden, inter]`. -/
structure GatedExperts (experts hidden inter : Nat) where
  gate : Bank (device := device) experts inter hidden
  up : Bank (device := device) experts inter hidden
  down : Bank (device := device) experts hidden inter
  deriving TensorStruct

/-- The routed-expert sum `Σ_p w[t,p] · expert_{idx[t,p]}(x[t])` in BF16, with
`expert_e(x) = down(silu(gate x) * up x)`, computed by one fused CUDA operation
straight from the packed banks. With `nativePrefill`, a large prefill on an SM12x
GPU quantizes the activations to NVFP4 per 16 values and uses block-scaled
tensor-core GEMMs; otherwise the activations stay BF16. -/
def GatedExperts.sum {experts hidden inter tokens k : Nat}
    (m : GatedExperts (device := device) experts hidden inter)
    (x : Tensor { device := device, shape := #[tokens, hidden], dtype := .BFloat16 })
    (ids : Indices #[tokens, k] experts device)
    (weights : Tensor { device := device, shape := #[tokens, k], dtype := .BFloat16 })
    (_cuda : device.IsCuda) (_tiles : 32 ∣ hidden ∧ 32 ∣ inter) (nativePrefill : Bool) :
    Tensor { device := device, shape := #[tokens, hidden], dtype := .BFloat16 } :=
  Tensor.ofRaw! (RawTensor.nvfp4ExpertSum! x.raw ids.toTensor.raw weights.raw
    m.gate.packed.raw m.gate.scale.raw m.gate.global.raw
    m.up.packed.raw m.up.scale.raw m.up.global.raw
    m.down.packed.raw m.down.scale.raw m.down.global.raw
    experts inter hidden nativePrefill)

end Tyr.Quantization.NVFP4
