#include "bievr_lio/tunnel/tunnel_classifier.h"

#include <onnxruntime_cxx_api.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "bievr_lio/tunnel/onnx_context.h"

namespace bievr::tunnel {
namespace {

constexpr int kHeight = 32;
constexpr int kWidth = 256;
constexpr int kPixels = kHeight * kWidth;
constexpr int64_t kShape[] = {1, 2, kHeight, kWidth};
constexpr double kFovDown = -30.0 * M_PI / 180.0;
constexpr double kFovUp = 30.0 * M_PI / 180.0;

}  // namespace

RasterImage makeInputVisualization(const std::vector<float>& input) {
  if (input.size() != static_cast<size_t>(2 * kPixels)) {
    throw std::invalid_argument("Tunnel classifier input must have 2*32*256 values");
  }

  RasterImage image;
  image.width = kWidth;
  image.height = kHeight;
  image.encoding = "rgb8";
  image.data.assign(static_cast<size_t>(3 * kPixels), 255);  // white background for empty cells
  for (int cell = 0; cell < kPixels; ++cell) {
    const float occ = std::isfinite(input[kPixels + cell]) ? input[kPixels + cell] : 0.0f;
    if (occ <= 0.5f) continue;
    float r_norm = std::isfinite(input[cell]) ? std::clamp(input[cell], 0.0f, 1.0f) : 0.0f;
    // Near -> deep cobalt blue (20, 72, 130); far -> soft sky cyan (115, 200, 232)
    image.data[3 * cell] = static_cast<uint8_t>(std::lround(20.0f + 95.0f * r_norm));
    image.data[3 * cell + 1] = static_cast<uint8_t>(std::lround(72.0f + 128.0f * r_norm));
    image.data[3 * cell + 2] = static_cast<uint8_t>(std::lround(130.0f + 102.0f * r_norm));
  }
  return image;
}

struct TunnelClassifier::Impl {
  Ort::SessionOptions options;
  Ort::Session session{nullptr};
  Ort::MemoryInfo memory{OnnxRuntimeContext::makeCpuMemoryInfo()};
  std::string input_name;
  std::string output_name;

  explicit Impl(const std::string& model_path)
      : options(OnnxRuntimeContext::makeCpuSessionOptions(2)) {
    session = Ort::Session(OnnxRuntimeContext::env(), model_path.c_str(), options);
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
      throw std::runtime_error("TunnelClassifier requires one input and one output");
    }
    const auto input_type = session.GetInputTypeInfo(0);
    const auto output_type = session.GetOutputTypeInfo(0);
    const auto input = input_type.GetTensorTypeAndShapeInfo();
    const auto output = output_type.GetTensorTypeAndShapeInfo();
    if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input.GetShape() != std::vector<int64_t>(std::begin(kShape), std::end(kShape)) ||
        output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output.GetElementCount() != 1) {
      throw std::runtime_error(
          "TunnelClassifier expects float32 [1,2,32,256] -> single float32 probability");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    input_name = session.GetInputNameAllocated(0, allocator).get();
    output_name = session.GetOutputNameAllocated(0, allocator).get();
  }
};

TunnelClassifier::TunnelClassifier(const std::string& model_path)
    : impl_(std::make_unique<Impl>(model_path)) {}

TunnelClassifier::~TunnelClassifier() = default;

double TunnelClassifier::predict(const StampedIntensityPointcloud& scan,
                                 double max_range_m) const {
  return predict(scan, max_range_m, nullptr);
}

double TunnelClassifier::predict(const StampedIntensityPointcloud& scan, double max_range_m,
                                 RasterImage* input_visualization) const {
  if (!(max_range_m > 0.0)) throw std::invalid_argument("Invalid classifier max range");

  std::vector<float> image(2 * kPixels, 0.0f);
  const double sentinel = max_range_m + 1.0;
  std::vector<double> nearest;
  if (scan.size() >= 16384) {
    nearest = tbb::parallel_reduce(
        tbb::blocked_range<size_t>(0, scan.size(), 4096), std::vector<double>(kPixels, sentinel),
        [&](const tbb::blocked_range<size_t>& r, std::vector<double> local) -> std::vector<double> {
          for (size_t i = r.begin(); i != r.end(); ++i) {
            const auto p = scan[i];
            const double x = p.x(), y = p.y(), z = p.z();
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            const double range = std::sqrt(x * x + y * y + z * z);
            if (!(range > 0.0 && range <= max_range_m)) continue;
            const double elevation = std::atan2(z, std::hypot(x, y));
            if (elevation < kFovDown || elevation >= kFovUp) continue;
            const double azimuth = std::atan2(y, x);
            const int col =
                std::min(kWidth - 1, static_cast<int>((azimuth + M_PI) * kWidth / (2.0 * M_PI)));
            const int row = std::min(
                kHeight - 1, static_cast<int>((kFovUp - elevation) * kHeight / (kFovUp - kFovDown)));
            const int cell = row * kWidth + col;
            if (range < local[cell]) local[cell] = range;
          }
          return local;
        },
        [](std::vector<double> a, const std::vector<double>& b) -> std::vector<double> {
          for (int c = 0; c < kPixels; ++c) {
            if (b[c] < a[c]) a[c] = b[c];
          }
          return a;
        });
  } else {
    nearest.assign(kPixels, sentinel);
    for (size_t i = 0; i < scan.size(); ++i) {
      const auto p = scan[i];
      const double x = p.x(), y = p.y(), z = p.z();
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
      const double range = std::sqrt(x * x + y * y + z * z);
      if (!(range > 0.0 && range <= max_range_m)) continue;
      const double elevation = std::atan2(z, std::hypot(x, y));
      if (elevation < kFovDown || elevation >= kFovUp) continue;
      const double azimuth = std::atan2(y, x);
      const int col =
          std::min(kWidth - 1, static_cast<int>((azimuth + M_PI) * kWidth / (2.0 * M_PI)));
      const int row = std::min(
          kHeight - 1, static_cast<int>((kFovUp - elevation) * kHeight / (kFovUp - kFovDown)));
      const int cell = row * kWidth + col;
      if (range < nearest[cell]) nearest[cell] = range;
    }
  }

  const double normalizer = std::log1p(max_range_m);
  for (int cell = 0; cell < kPixels; ++cell) {
    if (nearest[cell] > max_range_m) continue;
    image[cell] = static_cast<float>(std::log1p(nearest[cell]) / normalizer);
    image[kPixels + cell] = 1.0f;
  }

  if (input_visualization != nullptr) {
    *input_visualization = makeInputVisualization(image);
  }

  auto tensor = Ort::Value::CreateTensor<float>(impl_->memory, image.data(), image.size(), kShape,
                                                std::size(kShape));
  const char* in[] = {impl_->input_name.c_str()};
  const char* out[] = {impl_->output_name.c_str()};
  auto result = impl_->session.Run(Ort::RunOptions{nullptr}, in, &tensor, 1, out, 1);
  const double probability = result.at(0).GetTensorData<float>()[0];
  if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
    throw std::runtime_error("TunnelClassifier returned invalid probability");
  }
  return probability;
}

}  // namespace bievr::tunnel
