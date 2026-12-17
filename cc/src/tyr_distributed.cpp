/**
 * tyr_distributed.cpp - Distributed training primitives for Tyr
 *
 * Provides Lean FFI bindings for PyTorch distributed communication:
 * - Process group initialization and management
 * - Collective operations (reduce_scatter, all_gather, all_reduce, broadcast)
 * - Async operation handling with futures
 */

#include "tyr_nat.h"
#include <lean/lean.h>
#include "generated/tyr_ffi.h"
#include "tyr_try_result.h"
#include <torch/torch.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>

#if defined(USE_C10D_NCCL)
#include <c10/cuda/CUDAFunctions.h>
#endif

#if defined(USE_C10D_NCCL)
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#define TYR_HAS_NCCL 1
#endif

// ProcessGroupGloo.hpp declares nothing unless USE_C10D_GLOO is defined.
#define USE_C10D_GLOO
#include <torch/csrc/distributed/c10d/ProcessGroupGloo.hpp>

#ifndef TYR_HAS_NCCL
#define TYR_HAS_NCCL 0
#endif

#include <memory>
#include <string>
#include <mutex>
#include <limits>
#include <unordered_map>
#include <stdexcept>

#include "tyr_tensor.h"

namespace {

// Global process group state
c10::intrusive_ptr<c10d::Backend> g_process_group;
c10::intrusive_ptr<c10d::Store> g_store;
int g_rank = 0;
int g_world_size = 1;
bool g_initialized = false;
std::mutex g_dist_mutex;

// An asynchronous collective reads and writes its tensors until it is waited
// on. Holding them here makes them non-unique to in-place value updates
// (canReuseTensorValue in tyr.cpp), whatever the backend itself retains.
struct PendingWork {
    c10::intrusive_ptr<c10d::Work> work;
    std::vector<torch::Tensor> tensors;
};
std::unordered_map<uint64_t, PendingWork> g_pending_work;
std::atomic<uint64_t> g_next_work_id{1};

// A call into the process group or its store. Whether it succeeds depends on
// the backend, the peers and the network, none of which a Lean type carries, so
// its refusal is an outside failure.
template <typename F>
auto inGroup(F&& call) {
    return tyr::refusalAs<tyr::OutsideFailure>(std::forward<F>(call));
}

// Caller holds g_dist_mutex.
void requireInitialized() {
    TYR_OUTSIDE(g_initialized, "Process group not initialized");
}

// Work::wait throws on failure but returns false on abortion. Both outcomes
// must prevent exposing a collective result as successfully completed.
void waitForCompletion(const c10::intrusive_ptr<c10d::Work>& work) {
    const bool completed = inGroup([&] { return work->wait(); });
    TYR_OUTSIDE(completed, "Distributed operation was aborted");
}

// Caller holds g_dist_mutex. Returns the work ID, or 0 after a synchronous wait.
lean_object* completeCollective(c10::intrusive_ptr<c10d::Work> work,
                                std::vector<torch::Tensor> tensors, uint8_t async_op) {
    if (!async_op) {
        waitForCompletion(work);
        return lean_io_result_mk_ok(lean_box_uint64(0));
    }
    uint64_t work_id = g_next_work_id++;
    g_pending_work[work_id] = PendingWork{std::move(work), std::move(tensors)};
    return lean_io_result_mk_ok(lean_box_uint64(work_id));
}

enum class BackendKind { Gloo, Nccl };

// The arguments of an initialization come from the environment of the process.
// Validate before creating a TCPStore. In particular, unavailable backends
// must not rendezvous.
BackendKind validateInit(const std::string& backend, uint64_t rank, uint64_t world_size) {
    TYR_OUTSIDE(world_size != 0, "world_size must be positive");
    TYR_OUTSIDE(rank < world_size, "rank must be less than world_size");
    if (backend == "gloo") {
        return BackendKind::Gloo;
    }
    TYR_OUTSIDE(backend == "nccl", "Unsupported backend: ", backend);
    TYR_OUTSIDE(TYR_HAS_NCCL, "NCCL backend requested but ProcessGroupNCCL is unavailable in this build");
    return BackendKind::Nccl;
}

static_assert(tyr::lean::ReduceOpCount == 5, "reduceOpFromLean must map every Lean ReduceOp");

c10d::ReduceOp::RedOpType reduceOpFromLean(uint8_t op) {
    switch (static_cast<tyr::lean::ReduceOp>(op)) {
        case tyr::lean::ReduceOp::sum: return c10d::ReduceOp::SUM;
        case tyr::lean::ReduceOp::avg: return c10d::ReduceOp::AVG;
        case tyr::lean::ReduceOp::product: return c10d::ReduceOp::PRODUCT;
        case tyr::lean::ReduceOp::min: return c10d::ReduceOp::MIN;
        case tyr::lean::ReduceOp::max: return c10d::ReduceOp::MAX;
    }
    TYR_CONTRACT(false, "Invalid Lean ReduceOp tag: ", static_cast<unsigned>(op));
}

void maybeSetCurrentCudaDeviceFromTensor(const torch::Tensor& t) {
#if TYR_HAS_NCCL
    if (t.is_cuda()) {
        c10::cuda::set_device(static_cast<c10::DeviceIndex>(t.get_device()));
    }
#else
    (void)t;
#endif
}

} // anonymous namespace

extern "C" {

/**
 * Set the current CUDA device for this process.
 *
 * This should be called with LOCAL_RANK before NCCL collectives to avoid
 * duplicate-device communicator initialization.
 */
lean_object* lean_torch_dist_set_cuda_device(b_lean_obj_arg device_obj) {
  return tyr::ioCall("lean_torch_dist_set_cuda_device", [&] {
          const uint64_t device = tyr::outsideNatTo<c10::DeviceIndex>(device_obj, "CUDA device index");
  #if TYR_HAS_NCCL
          if (!torch::cuda::is_available()) {
              return lean_io_result_mk_ok(lean_box(0));
          }
          inGroup([&] { c10::cuda::set_device(static_cast<c10::DeviceIndex>(device)); });
  #else
          (void)device;
  #endif
          return lean_io_result_mk_ok(lean_box(0));
  });
}

/**
 * Initialize the distributed process group.
 *
 * @param backend_obj - String: "nccl" or "gloo"
 * @param master_addr_obj - String: Master address (e.g., "localhost")
 * @param master_port - Port number for rendezvous
 * @param rank - This process's rank
 * @param world_size - Total number of processes
 */
lean_object* lean_torch_dist_init_process_group(
    b_lean_obj_arg backend_obj,
    b_lean_obj_arg master_addr_obj,
    b_lean_obj_arg master_port_obj,
    b_lean_obj_arg rank_obj,
    b_lean_obj_arg world_size_obj) {
  return tyr::ioCall("lean_torch_dist_init_process_group", [&] {
  const uint64_t master_port = tyr::outsideNatTo<uint16_t>(master_port_obj, "master_port");
  const uint64_t rank = tyr::outsideNatTo<int>(rank_obj, "rank");
  const uint64_t world_size = tyr::outsideNatTo<int>(world_size_obj, "world_size");
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      TYR_OUTSIDE(!g_initialized, "Process group already initialized");

          std::string backend(lean_string_cstr(backend_obj));
          std::string master_addr(lean_string_cstr(master_addr_obj));

          const auto kind = validateInit(backend, rank, world_size);
          const auto native_rank = static_cast<int>(rank);
          const auto native_world_size = static_cast<int>(world_size);

          // Create TCP store for rendezvous
          bool is_master = (rank == 0);
          auto store_opts = c10d::TCPStoreOptions();
          store_opts.port = static_cast<uint16_t>(master_port);
          store_opts.isServer = is_master;
          store_opts.numWorkers = native_world_size;
          store_opts.waitWorkers = true;

          auto store = inGroup([&] {
              return c10::make_intrusive<c10d::TCPStore>(master_addr, store_opts);
          });
          c10::intrusive_ptr<c10d::Backend> process_group;

          inGroup([&] {
              if (kind == BackendKind::Nccl) {
  #if TYR_HAS_NCCL
                  auto options = c10d::ProcessGroupNCCL::Options::create();
                  options->is_high_priority_stream = true;
                  process_group = c10::make_intrusive<c10d::ProcessGroupNCCL>(
                      store, native_rank, native_world_size, options);
  #endif
              } else {
                  auto options = c10d::ProcessGroupGloo::Options::create();
                  options->devices.push_back(c10d::ProcessGroupGloo::createDefaultDevice());
                  process_group = c10::make_intrusive<c10d::ProcessGroupGloo>(
                      store, native_rank, native_world_size, options);
              }
          });

          // Local RAII owns both resources until construction has fully succeeded.
          g_store = std::move(store);
          g_process_group = std::move(process_group);
          g_rank = native_rank;
          g_world_size = native_world_size;
          g_initialized = true;
          return lean_io_result_mk_ok(lean_box(0));
  });
}

/**
 * Get the rank of this process.
 */
lean_object* lean_torch_dist_get_rank() {
  return tyr::ioCall("lean_torch_dist_get_rank", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);
      requireInitialized();
      return lean_io_result_mk_ok(lean_uint64_to_nat(static_cast<uint64_t>(g_rank)));
  });
}

/**
 * Get the world size (total number of processes).
 */
lean_object* lean_torch_dist_get_world_size() {
  return tyr::ioCall("lean_torch_dist_get_world_size", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);
      requireInitialized();
      return lean_io_result_mk_ok(lean_uint64_to_nat(static_cast<uint64_t>(g_world_size)));
  });
}

/**
 * Check if distributed is initialized.
 */
lean_object* lean_torch_dist_is_initialized() {
      std::lock_guard<std::mutex> lock(g_dist_mutex);
      return lean_io_result_mk_ok(lean_box(g_initialized ? 1 : 0));
}

/**
 * Destroy the process group and clean up resources.
 */
lean_object* lean_torch_dist_destroy_process_group() {
  return tyr::ioCall("lean_torch_dist_destroy_process_group", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);
      // Attempt every wait, including after an earlier failure. Always release
      // residual state, even when initialization never reached its commit point.
      std::exception_ptr first_error;
      for (auto& [id, pending] : g_pending_work) {
          try {
              if (pending.work) waitForCompletion(pending.work);
          } catch (...) {
              if (!first_error) first_error = std::current_exception();
          }
      }
      g_pending_work.clear();
      g_process_group.reset();
      g_store.reset();
      g_initialized = false;
      g_rank = 0;
      g_world_size = 1;
      if (first_error) std::rethrow_exception(first_error);
      return lean_io_result_mk_ok(lean_box(0));
  });
}

/**
 * Barrier - synchronize all processes.
 */
lean_object* lean_torch_dist_barrier() {
  return tyr::ioCall("lean_torch_dist_barrier", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      requireInitialized();

      c10d::BarrierOptions opts;
      auto work = inGroup([&] { return g_process_group->barrier(opts); });
      waitForCompletion(work);
      return lean_io_result_mk_ok(lean_box(0));
  });
}

/**
 * All-reduce operation: sum tensors across all processes.
 *
 * @param tensor - Input/output tensor (in-place reduction)
 * @param op - Reduce operation (0=SUM, 1=AVG, 2=PRODUCT, 3=MIN, 4=MAX)
 * @param async_op - If true, returns work ID for async wait
 */
lean_object* lean_torch_dist_all_reduce(
    b_lean_obj_arg tensor,
    uint8_t op,
    uint8_t async_op) {
  return tyr::ioCall("lean_torch_dist_all_reduce", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      requireInitialized();

      auto t = borrowTensor(tensor);
      maybeSetCurrentCudaDeviceFromTensor(t);
      std::vector<torch::Tensor> tensors = {t};

      c10d::AllreduceOptions opts;
      opts.reduceOp = c10d::ReduceOp(reduceOpFromLean(op));

      auto work = inGroup([&] { return g_process_group->allreduce(tensors, opts); });

      return completeCollective(std::move(work), {t}, async_op);
  });
}

/**
 * Broadcast tensor from source rank to all other processes.
 *
 * @param tensor - Input/output tensor
 * @param src_rank - Source rank to broadcast from
 */
lean_object* lean_torch_dist_broadcast(
    b_lean_obj_arg tensor,
    b_lean_obj_arg src_rank_obj) {
  return tyr::ioCall("lean_torch_dist_broadcast", [&] {
  const uint64_t src_rank = tyr::outsideNatTo<int>(src_rank_obj, "src_rank");
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      requireInitialized();

      TYR_OUTSIDE(src_rank < static_cast<uint64_t>(g_world_size),
          "broadcast source rank must be less than world_size");
      auto t = borrowTensor(tensor);
      maybeSetCurrentCudaDeviceFromTensor(t);
      std::vector<torch::Tensor> tensors = {t};

      c10d::BroadcastOptions opts;
      opts.rootRank = static_cast<int>(src_rank);

      auto work = inGroup([&] { return g_process_group->broadcast(tensors, opts); });
      waitForCompletion(work);

      return lean_io_result_mk_ok(lean_box(0));
  });
}

/**
 * Reduce-scatter: reduce and distribute results to all processes.
 * Each process gets a different portion of the reduced tensor.
 *
 * @param output - Output tensor (portion for this rank)
 * @param input - Input tensor to reduce
 * @param op - Reduce operation
 * @param async_op - If true, returns work ID
 */
lean_object* lean_torch_dist_reduce_scatter_tensor(
    b_lean_obj_arg output,
    b_lean_obj_arg input,
    uint8_t op,
    uint8_t async_op) {
  return tyr::ioCall("lean_torch_dist_reduce_scatter_tensor", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      requireInitialized();

      auto out_tensor = borrowTensor(output);
      auto in_tensor = borrowTensor(input);
      maybeSetCurrentCudaDeviceFromTensor(out_tensor);

      c10d::ReduceScatterOptions opts;
      opts.reduceOp = c10d::ReduceOp(reduceOpFromLean(op));

      // reduce_scatter_tensor expects output and a list of inputs (one per rank)
      std::vector<torch::Tensor> input_tensors;
      // Split input tensor into world_size chunks
      auto chunks = in_tensor.chunk(g_world_size);
      for (auto& chunk : chunks) {
          input_tensors.push_back(chunk);
      }

      std::vector<torch::Tensor> output_tensors = {out_tensor};
      std::vector<std::vector<torch::Tensor>> input_tensor_lists = {input_tensors};
      auto work = inGroup([&] {
          return g_process_group->reduce_scatter(output_tensors, input_tensor_lists, opts);
      });

      return completeCollective(std::move(work), {out_tensor, in_tensor}, async_op);
  });
}

/**
 * Reduce-scatter from an explicit list of input tensors.
 *
 * This matches PyTorch DistMuon semantics where each rank provides a list
 * of per-owner gradients (one tensor per rank in the process group).
 *
 * @param output - Output tensor for this rank
 * @param inputs - Array of input tensors (must have length world_size)
 * @param op - Reduce operation
 */
lean_object* lean_torch_dist_reduce_scatter_list(
    b_lean_obj_arg output,
    b_lean_obj_arg inputs,
    uint8_t op) {
  return tyr::ioCall("lean_torch_dist_reduce_scatter_list", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      requireInitialized();

      auto out_tensor = borrowTensor(output);
      maybeSetCurrentCudaDeviceFromTensor(out_tensor);

      size_t n = lean_array_size(inputs);
      TYR_OUTSIDE(n == static_cast<size_t>(g_world_size),
          "reduce_scatter_list requires inputs length == world size");

      std::vector<torch::Tensor> input_tensors;
      input_tensors.reserve(n);
      for (size_t i = 0; i < n; i++) {
          auto tensor_obj = lean_array_get_core(inputs, i);
          input_tensors.push_back(borrowTensor(tensor_obj));
      }

      c10d::ReduceScatterOptions opts;
      opts.reduceOp = c10d::ReduceOp(reduceOpFromLean(op));

      std::vector<torch::Tensor> output_tensors = {out_tensor};
      std::vector<std::vector<torch::Tensor>> input_tensor_lists = {input_tensors};
      auto work = inGroup([&] {
          return g_process_group->reduce_scatter(output_tensors, input_tensor_lists, opts);
      });
      waitForCompletion(work);

      return lean_io_result_mk_ok(lean_box(0));
  });
}

/**
 * All-gather: gather tensors from all processes to all processes.
 *
 * @param output - Output tensor (concatenated from all ranks)
 * @param input - Input tensor from this rank
 * @param async_op - If true, returns work ID
 */
lean_object* lean_torch_dist_all_gather_into_tensor(
    b_lean_obj_arg output,
    b_lean_obj_arg input,
    uint8_t async_op) {
  return tyr::ioCall("lean_torch_dist_all_gather_into_tensor", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      requireInitialized();

      auto out_tensor = borrowTensor(output);
      auto in_tensor = borrowTensor(input);
      maybeSetCurrentCudaDeviceFromTensor(in_tensor);

      // Split output into world_size chunks to receive each rank's data
      auto output_chunks = out_tensor.chunk(g_world_size);
      std::vector<torch::Tensor> output_list;
      for (auto& chunk : output_chunks) {
          output_list.push_back(chunk);
      }

      std::vector<std::vector<torch::Tensor>> output_tensor_lists = {output_list};
      std::vector<torch::Tensor> input_tensors = {in_tensor};
      auto work = inGroup([&] {
          return g_process_group->allgather(output_tensor_lists, input_tensors);
      });

      return completeCollective(std::move(work), {out_tensor, in_tensor}, async_op);
  });
}

/**
 * All-gather into an explicit list of output tensors.
 *
 * This matches PyTorch DistMuon semantics where each rank gathers one updated
 * owner tensor into a list of per-owner destination tensors.
 *
 * @param outputs - Array of output tensors (must have length world_size)
 * @param input - Input tensor from this rank
 */
lean_object* lean_torch_dist_all_gather_list(
    b_lean_obj_arg outputs,
    b_lean_obj_arg input) {
  return tyr::ioCall("lean_torch_dist_all_gather_list", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      requireInitialized();

      auto in_tensor = borrowTensor(input);
      maybeSetCurrentCudaDeviceFromTensor(in_tensor);

      size_t n = lean_array_size(outputs);
      TYR_OUTSIDE(n == static_cast<size_t>(g_world_size),
          "all_gather_list requires outputs length == world size");

      std::vector<torch::Tensor> output_list;
      output_list.reserve(n);
      for (size_t i = 0; i < n; i++) {
          auto tensor_obj = lean_array_get_core(outputs, i);
          output_list.push_back(borrowTensor(tensor_obj));
      }

      std::vector<std::vector<torch::Tensor>> output_tensor_lists = {output_list};
      std::vector<torch::Tensor> input_tensors = {in_tensor};
      auto work = inGroup([&] {
          return g_process_group->allgather(output_tensor_lists, input_tensors);
      });
      waitForCompletion(work);

      return lean_io_result_mk_ok(lean_box(0));
  });
}

/**
 * Wait for an async operation to complete.
 *
 * @param work_id - Work ID returned from async operation
 */
lean_object* lean_torch_dist_wait(uint64_t work_id) {
  return tyr::ioCall("lean_torch_dist_wait", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      auto it = g_pending_work.find(work_id);
      TYR_OUTSIDE(it != g_pending_work.end(), "Invalid work ID");

      // Remove before waiting so a failed wait releases the handle exactly once;
      // the local owner keeps work and tensors alive until exit.
      auto pending = std::move(it->second);
      g_pending_work.erase(it);
      waitForCompletion(pending.work);
      return lean_io_result_mk_ok(lean_box(0));
  });
}

/**
 * Check if an async operation completed successfully (non-blocking).
 * Polling retains the handle; wait must still synchronize and release it.
 *
 * @param work_id - Work ID
 * @return Bool - true if complete
 */
lean_object* lean_torch_dist_is_completed(uint64_t work_id) {
  return tyr::ioCall("lean_torch_dist_is_completed", [&] {
      std::lock_guard<std::mutex> lock(g_dist_mutex);

      auto it = g_pending_work.find(work_id);
      TYR_OUTSIDE(it != g_pending_work.end(), "Invalid work ID");

      const auto& work = it->second.work;
      const bool completed = inGroup([&] { return work->isCompleted(); });
      if (completed && !work->isSuccess()) {
          inGroup([&] {
              if (auto error = work->exception()) std::rethrow_exception(error);
          });
          TYR_OUTSIDE(false, "Distributed operation did not complete successfully");
      }
      return lean_io_result_mk_ok(lean_box(completed ? 1 : 0));
  });
}

} // extern "C"
