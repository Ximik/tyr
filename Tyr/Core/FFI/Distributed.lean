import Tyr.Core.FFI.Basic

/-! Native process-group and collective bindings. The typed API is in
`Tyr.Lib.Distributed`; `Native` holds the raw-handle entry points it wraps. -/

namespace Tyr.Distributed

/-- Reduce operation for collective communications -/
inductive ReduceOp where
  | sum     : ReduceOp
  | avg     : ReduceOp
  | product : ReduceOp
  | min     : ReduceOp
  | max     : ReduceOp
  deriving Repr, BEq

/-- Initialize the distributed process group.

    Args:
    - backend: "nccl" for GPU, "gloo" for CPU
    - masterAddr: Address of rank 0 process (e.g., "localhost")
    - masterPort: Port for rendezvous
    - rank: This process's rank (0 to worldSize-1)
    - worldSize: Total number of processes

    Invalid bounds and unavailable/unknown backends fail before rendezvous.
    Initialization publishes process-group state only after construction succeeds.
-/
@[extern "lean_torch_dist_init_process_group"]
opaque initProcessGroup (backend masterAddr : @& String) (masterPort rank worldSize : @& Nat) : IO Unit

/-- Set the current CUDA device for this process (typically LOCAL_RANK).
    Indices outside the native DeviceIndex range fail on every build. -/
@[extern "lean_torch_dist_set_cuda_device"]
opaque setCudaDevice (device : @& Nat) : IO Unit

/-- Get the rank of this process -/
@[extern "lean_torch_dist_get_rank"]
opaque getRank : IO Nat

/-- Get the world size (total number of processes) -/
@[extern "lean_torch_dist_get_world_size"]
opaque getWorldSize : IO Nat

/-- Check if distributed is initialized -/
@[extern "lean_torch_dist_is_initialized"]
opaque isInitialized : IO Bool

/-- Await pending work and release all process-group resources. Cleanup attempts
    every pending work item and resets state even when waiting fails, then reports
    the first failure. Calling this while uninitialized is safe. -/
@[extern "lean_torch_dist_destroy_process_group"]
opaque destroyProcessGroup : IO Unit

/-- Synchronize all processes (barrier) -/
@[extern "lean_torch_dist_barrier"]
opaque barrier : IO Unit

/-- An asynchronous collective operation that has been launched. Only the
collectives make one. -/
structure WorkHandle where
  private mk ::
  private id : UInt64

namespace Native

/-- Await an async operation, reporting failure or abortion and consuming its
    handle. A second wait on the same handle is an error. -/
@[extern "lean_torch_dist_wait"]
opaque waitImpl (work : WorkHandle) : IO Unit

/-- All-reduce: sum/avg/etc tensors across all processes (in-place).

    Args:
    - tensor: Input/output tensor (modified in-place)
    - op: Reduce operation (sum, avg, etc.)
    - asyncOp: If true, returns work handle for async wait

    Returns the launched work if async; otherwise the operation has completed
    and the result is not a work to wait for.
-/
@[extern "lean_torch_dist_all_reduce"]
opaque allReduceImpl (tensor : @& RawTensor) (op : ReduceOp) (asyncOp : UInt8) : IO WorkHandle

/-- Broadcast tensor from source rank to all processes (in-place).

    Args:
    - tensor: Input/output tensor
    - srcRank: Source rank to broadcast from
-/
@[extern "lean_torch_dist_broadcast"]
opaque broadcastImpl (tensor : @& RawTensor) (srcRank : @& Nat) : IO Unit

/-- Reduce-scatter: reduce tensors and scatter results to all processes.

    Each process gets a different portion of the reduced tensor.
    Input is split into worldSize chunks, reduced, and each rank gets one chunk.
    The output buffer is written in place.

    Returns the launched work if async, as `allReduceImpl` does.
-/
@[extern "lean_torch_dist_reduce_scatter_tensor"]
opaque reduceScatterImpl (output : @& RawTensor) (input : @& RawTensor)
    (op : ReduceOp) (asyncOp : UInt8) : IO WorkHandle

/-- Reduce-scatter from an explicit list of per-rank inputs.

    This mirrors `torch.distributed.reduce_scatter` where each rank contributes
    a list of tensors (one per rank). Every contribution and the output share
    one spec; the list length must equal world size.
-/
@[extern "lean_torch_dist_reduce_scatter_list"]
opaque reduceScatterListImpl (output : @& RawTensor) (inputs : @& Array RawTensor)
    (op : ReduceOp) : IO Unit

/-- All-gather: gather tensors from all processes to all processes.
    The output buffer (leading axis = worldSize × input's) is written in place.

    Returns the launched work if async, as `allReduceImpl` does.
-/
@[extern "lean_torch_dist_all_gather_into_tensor"]
opaque allGatherImpl (output : @& RawTensor) (input : @& RawTensor)
    (asyncOp : UInt8) : IO WorkHandle

/-- All-gather into an explicit list of output tensors.

    This mirrors `torch.distributed.all_gather` where each rank provides one
    input tensor and receives the gathered outputs in a list; every output
    shares the input's spec.
-/
@[extern "lean_torch_dist_all_gather_list"]
opaque allGatherListImpl (outputs : @& Array RawTensor) (input : @& RawTensor) : IO Unit

/-- Poll for successful completion without consuming the work handle.
    Pending work returns false; failed work or a handle already waited on returns an error.
    Call `wait` even after a true result to synchronize and release the work. -/
@[extern "lean_torch_dist_is_completed"]
opaque isCompletedImpl (work : WorkHandle) : IO Bool

end Native

end Tyr.Distributed
