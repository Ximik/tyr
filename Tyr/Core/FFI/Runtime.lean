import Tyr.Core.FFI.Basic

/-! Native runtime services: device acquisition, CUDA streams and events,
file helpers, and the global RNG seed. Re-exported by `Tyr.Core.Torch`. -/

namespace Tyr

namespace Device

/-- Acquire an available CUDA device, checking its ordinal before producing a
placement that pure tensor operations can accept. -/
@[extern "lean_torch_device_cuda"]
opaque cuda (index : Nat := 0) : IO Device :=
  throw (IO.userError "Device.cuda requires the native runtime")

/-- Acquire the MPS device after checking backend availability. -/
@[extern "lean_torch_device_mps"]
opaque mps : IO Device :=
  throw (IO.userError "Device.mps requires the native runtime")

end Device

/-- Check if CUDA is available -/
@[extern "lean_torch_cuda_is_available"]
opaque cudaIsAvailable : IO Bool

/-- A CUDA stream (`cudaStream_t`). Only `cudaCurrentStream` makes one. -/
structure CudaStream where
  private mk ::
  private raw : UInt64

/-- The current stream of the current CUDA device. -/
@[extern "lean_torch_cuda_current_stream"]
opaque cudaCurrentStream : IO CudaStream

/-- Synchronize CUDA device; useful for deterministic validation around custom kernels. -/
@[extern "lean_torch_cuda_synchronize"]
opaque cudaSynchronize : IO Unit

/-- A CUDA event for device-side benchmark timing. Only `cudaEventCreate` makes
one. -/
structure CudaEvent where
  private mk ::
  private raw : UInt64

@[extern "lean_torch_cuda_event_create"]
opaque cudaEventCreate : IO CudaEvent

@[extern "lean_torch_cuda_event_record"]
opaque cudaEventRecord (event : CudaEvent) (stream : CudaStream) : IO Unit

@[extern "lean_torch_cuda_event_synchronize"]
opaque cudaEventSynchronize (event : CudaEvent) : IO Unit

@[extern "lean_torch_cuda_event_elapsed_ms"]
opaque cudaEventElapsedMs (start stop : CudaEvent) : IO Float

@[extern "lean_torch_cuda_event_destroy"]
opaque cudaEventDestroy (event : CudaEvent) : IO Unit

/-- Check if MPS (Metal Performance Shaders) is available -/
@[extern "lean_torch_mps_is_available"]
opaque mpsIsAvailable : IO Bool

namespace Data

@[extern "lean_torch_bin_file_token_count"]
opaque binFileTokenCount (path : @& String) : IO Nat

/-- High-quality mono resampling. Equal-rate and empty inputs retain the input array. -/
@[extern "lean_torch_resample_soxr_hq"]
opaque resampleSoxrHq (samples : @& Array Float) (origSr targetSr : @& PosNat) : Array Float

end Data

@[extern "lean_torch_get_live_tensors"]
opaque getLiveTensors : IO UInt64

/-- Seed the default CPU generator. CUDA generators are currently unchanged. -/
@[extern "lean_torch_manual_seed"]
opaque manualSeed (seed : UInt64) : IO Unit

end Tyr
