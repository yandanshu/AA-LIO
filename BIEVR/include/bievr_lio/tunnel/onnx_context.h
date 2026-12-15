#ifndef BIEVR_LIO_TUNNEL_ONNX_CONTEXT_H_
#define BIEVR_LIO_TUNNEL_ONNX_CONTEXT_H_

#include <onnxruntime_cxx_api.h>

#include <string>

namespace bievr::tunnel {

// Process-wide shared ONNX Runtime environment (single Ort::Env per process).
class OnnxRuntimeContext {
 public:
  static Ort::Env& env();
  static Ort::SessionOptions makeCpuSessionOptions(int num_threads = 1);
  static Ort::MemoryInfo makeCpuMemoryInfo();
};

}  // namespace bievr::tunnel

#endif  // BIEVR_LIO_TUNNEL_ONNX_CONTEXT_H_
