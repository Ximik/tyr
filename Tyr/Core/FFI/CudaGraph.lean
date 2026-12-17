import Tyr.Core.FFI.Basic

/-! Experiment: one process-wide CUDA graph. Ops issued between
`cudaGraphCaptureBegin` and `cudaGraphCaptureEnd` are recorded, not run;
`cudaGraphReplay` runs the recording with the same buffers and arguments. -/

namespace Tyr.CudaGraph

@[extern "lean_tyr_cuda_graph_capture_begin"]
opaque captureBegin : IO Unit

@[extern "lean_tyr_cuda_graph_capture_end"]
opaque captureEnd : IO Unit

@[extern "lean_tyr_cuda_graph_replay"]
opaque replay : IO Unit

/-- `tensor` itself; pure code reading the result runs after this action. -/
@[extern "lean_tyr_graph_pass"]
opaque pass (tensor : RawTensor) : IO RawTensor

/-- Nothing; pure code producing `tensor` runs before this action. -/
@[extern "lean_tyr_graph_use"]
opaque use (tensor : @& RawTensor) : IO Unit

/-- Write `src` into the storage of `dst` in place, even when `dst` is shared. -/
@[extern "lean_tyr_graph_assign"]
opaque assign (dst src : @& RawTensor) : IO Unit

/-- Run the following ops on the side stream capture uses, until `sideStreamEnd`. -/
@[extern "lean_tyr_side_stream_begin"]
opaque sideStreamBegin : IO Unit

@[extern "lean_tyr_side_stream_end"]
opaque sideStreamEnd : IO Unit

end Tyr.CudaGraph
