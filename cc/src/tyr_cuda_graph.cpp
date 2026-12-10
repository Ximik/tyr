// Experiment: one process-wide CUDA graph, recorded from the ops Lean issues
// between capture begin and end, replayed on the current stream.
#include "generated/tyr_ffi.h"
#include "tyr_try_result.h"
#include "tyr_tensor.h"
#include <torch/torch.h>
#include <lean/lean.h>
#include <memory>
#include <optional>

#if defined(TYR_HAS_TORCH_CUDA) && defined(__has_include)
#if __has_include(<ATen/cuda/CUDAGraph.h>)
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#define TYR_HAS_CUDA_GRAPH 1
#endif
#endif
#ifndef TYR_HAS_CUDA_GRAPH
#define TYR_HAS_CUDA_GRAPH 0
#endif

namespace {
#if TYR_HAS_CUDA_GRAPH
std::unique_ptr<at::cuda::CUDAGraph> graph;
std::optional<c10::cuda::CUDAStream> previousStream;
#endif
constexpr const char* noGraphs = "this build has no CUDA graphs";
}

extern "C" lean_object* lean_tyr_cuda_graph_capture_begin() {
  return tyr::ioCall("cudaGraphCaptureBegin", [&] {
#if TYR_HAS_CUDA_GRAPH
    c10::cuda::device_synchronize();
    graph = std::make_unique<at::cuda::CUDAGraph>();
    previousStream = c10::cuda::getCurrentCUDAStream();
    // Capture needs a stream other than the default one.
    c10::cuda::setCurrentCUDAStream(c10::cuda::getStreamFromPool());
    graph->capture_begin();
    return lean_io_result_mk_ok(lean_box(0));
#else
    return tyr::ioErrorResult("cudaGraphCaptureBegin", noGraphs);
#endif
  });
}

extern "C" lean_object* lean_tyr_cuda_graph_capture_end() {
  return tyr::ioCall("cudaGraphCaptureEnd", [&] {
#if TYR_HAS_CUDA_GRAPH
    graph->capture_end();
    c10::cuda::setCurrentCUDAStream(*previousStream);
    c10::cuda::device_synchronize();
    return lean_io_result_mk_ok(lean_box(0));
#else
    return tyr::ioErrorResult("cudaGraphCaptureEnd", noGraphs);
#endif
  });
}

extern "C" lean_object* lean_tyr_cuda_graph_replay() {
  return tyr::ioCall("cudaGraphReplay", [&] {
#if TYR_HAS_CUDA_GRAPH
    graph->replay();
    return lean_io_result_mk_ok(lean_box(0));
#else
    return tyr::ioErrorResult("cudaGraphReplay", noGraphs);
#endif
  });
}

extern "C" lean_object* lean_tyr_graph_pass(lean_object* tensor) {
  return lean_io_result_mk_ok(tensor);
}

extern "C" lean_object* lean_tyr_graph_use(b_lean_obj_arg) {
  return lean_io_result_mk_ok(lean_box(0));
}

// Experiment: write `src` into the storage of `dst`, whoever else holds it, so a
// recorded step can update its parameters and its static buffers in place.
extern "C" lean_object* lean_tyr_graph_assign(b_lean_obj_arg dst, b_lean_obj_arg src) {
  return tyr::ioCall("graphAssign", [&] {
    torch::NoGradGuard guard;
    borrowTensor(dst).detach().copy_(borrowTensor(src));
    return lean_io_result_mk_ok(lean_box(0));
  });
}
