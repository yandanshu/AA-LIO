#include "bievr_lio/tunnel/onnx_context.h"

namespace bievr::tunnel {

Ort::Env& OnnxRuntimeContext::env() {
  static Ort::Env instance(ORT_LOGGING_LEVEL_WARNING, "bievr_tunnel_onnx");
  return instance;
}

Ort::SessionOptions OnnxRuntimeContext::makeCpuSessionOptions(int num_threads) {
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(num_threads);
  options.SetInterOpNumThreads(1);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  return options;
}

Ort::MemoryInfo OnnxRuntimeContext::makeCpuMemoryInfo() {
  return Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
}

}  // namespace bievr::tunnel
