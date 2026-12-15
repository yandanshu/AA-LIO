#include "bievr_lio/tunnel/semantic_filter.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <iterator>
#include <stdexcept>

#include "bievr_lio/log++.h"
#include "bievr_lio/timing.h"
#include "bievr_lio/tunnel/onnx_context.h"

namespace bievr::tunnel {
namespace {

constexpr int64_t kInputShape[] = {1, CrossSectionGrid::kChannels, CrossSectionGrid::kHeight,
                                   CrossSectionGrid::kWidth};
constexpr int64_t kOutputShape[] = {1, CrossSectionGrid::kHeight, CrossSectionGrid::kWidth};

}  // namespace

struct SemanticFilter::Impl {
  Ort::SessionOptions options;
  Ort::Session session{nullptr};
  Ort::MemoryInfo memory{OnnxRuntimeContext::makeCpuMemoryInfo()};
  std::string input_name;
  std::string output_name;

  explicit Impl(const std::string& model_path)
      : options(OnnxRuntimeContext::makeCpuSessionOptions(4)) {
    session = Ort::Session(OnnxRuntimeContext::env(), model_path.c_str(), options);
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
      throw std::runtime_error("SemanticFilter model must have one input and one output");
    }
    const auto input_info = session.GetInputTypeInfo(0);
    const auto output_info = session.GetOutputTypeInfo(0);
    const auto input = input_info.GetTensorTypeAndShapeInfo();
    const auto output = output_info.GetTensorTypeAndShapeInfo();
    if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input.GetShape() != std::vector<int64_t>(std::begin(kInputShape), std::end(kInputShape)) ||
        output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
        output.GetShape() !=
            std::vector<int64_t>(std::begin(kOutputShape), std::end(kOutputShape))) {
      throw std::runtime_error(
          "SemanticFilter expects float32 [1,3,128,256] -> uint8 [1,128,256]");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    input_name = session.GetInputNameAllocated(0, allocator).get();
    output_name = session.GetOutputNameAllocated(0, allocator).get();
  }
};

SemanticFilter::SemanticFilter(SemanticFilterConfig config) : config_(std::move(config)) {
  if (config_.enabled && !config_.model_path.empty()) {
    impl_ = std::make_unique<Impl>(config_.model_path);
    LOG(I, "Semantic filter model: " << config_.model_path);
  }
}

SemanticFilter::~SemanticFilter() = default;

std::vector<uint8_t> SemanticFilter::dilateMask(const std::vector<uint8_t>& mask, int width,
                                                int height, int radius) {
  if (radius <= 0) return mask;
  if (width <= 0 || height <= 0 ||
      mask.size() != static_cast<size_t>(width) * static_cast<size_t>(height)) {
    throw std::invalid_argument("Invalid semantic mask dimensions");
  }
  std::vector<uint8_t> dilated(mask.size(), 0);
  for (int row = 0; row < height; ++row) {
    for (int col = 0; col < width; ++col) {
      if (!mask[static_cast<size_t>(row) * width + col]) continue;
      const int r0 = std::max(0, row - radius);
      const int r1 = std::min(height - 1, row + radius);
      const int c0 = std::max(0, col - radius);
      const int c1 = std::min(width - 1, col + radius);
      for (int r = r0; r <= r1; ++r) {
        for (int c = c0; c <= c1; ++c) {
          dilated[static_cast<size_t>(r) * width + c] = 1;
        }
      }
    }
  }
  return dilated;
}

RasterImage SemanticFilter::emptyMaskImage() {
  RasterImage img;
  img.width = CrossSectionGrid::kWidth;
  img.height = CrossSectionGrid::kHeight;
  img.data.assign(CrossSectionGrid::kPixels, 0);
  return img;
}

std::vector<uint8_t> SemanticFilter::predictMask(const CrossSectionGrid& grid) const {
  if (!impl_) throw std::runtime_error("SemanticFilter ONNX session not initialized");
  if (grid.values.size() != CrossSectionGrid::kChannels * CrossSectionGrid::kPixels) {
    throw std::invalid_argument("Invalid cross-section grid size");
  }

  timing::Timer input_timer("06c1_semantic_input");
  std::vector<float> model_input = toQuantizedModelInput(grid);
  input_timer.Stop();

  auto input = Ort::Value::CreateTensor<float>(impl_->memory, model_input.data(),
                                               model_input.size(), kInputShape,
                                               std::size(kInputShape));
  const char* input_names[] = {impl_->input_name.c_str()};
  const char* output_names[] = {impl_->output_name.c_str()};

  timing::Timer forward_timer("06c2_semantic_forward");
  auto outputs =
      impl_->session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
  forward_timer.Stop();

  timing::Timer output_timer("06c3_semantic_output");
  if (outputs.size() != 1 || !outputs[0].IsTensor() ||
      outputs[0].GetTensorTypeAndShapeInfo().GetElementCount() != CrossSectionGrid::kPixels) {
    throw std::runtime_error("SemanticFilter returned invalid output tensor");
  }
  const uint8_t* classes = outputs[0].GetTensorData<uint8_t>();
  std::vector<uint8_t> occupied_prediction(CrossSectionGrid::kPixels, 0);
  for (size_t i = 0; i < CrossSectionGrid::kPixels; ++i) {
    if (classes[i] > 1) throw std::runtime_error("SemanticFilter returned unknown class id");
    occupied_prediction[i] = (classes[i] == 1 && grid.values[i] > 0.5f) ? 1 : 0;
  }
  output_timer.Stop();
  return occupied_prediction;
}

SemanticFilterResult SemanticFilter::filterScan(const Pointcloud& points_I,
                                                const IntensityView& intensities,
                                                const std::vector<double>& raw_reflectivity,
                                                const Transform& T_W_I, const V3& sensor_origin_W,
                                                const V3& axis_W, const V3& gravity_up_W,
                                                bool run_inference, double curvature,
                                                double min_axial_m, double max_axial_m) const {
  SemanticFilterResult result;
  result.mask_image = emptyMaskImage();
  if (points_I.empty()) return result;

  try {
    const double eff_curvature =
        (config_.curved_projection && std::isfinite(curvature))
            ? std::clamp(curvature, -config_.max_curvature_inv_m, config_.max_curvature_inv_m)
            : 0.0;
    const SectionBasis basis = makeSectionBasis(sensor_origin_W, axis_W, gravity_up_W,
                                                eff_curvature, config_.max_axial_range_m,
                                                min_axial_m, max_axial_m);
    result.section_basis = basis;
    timing::Timer grid_timer("06b_cross_section_grid");
    result.grid = buildCrossSectionGrid(points_I, raw_reflectivity, T_W_I, basis);
    grid_timer.Stop();

    if (!run_inference || !impl_) return result;

    timing::Timer infer_timer("06c_semantic_inference");
    const auto raw_mask = predictMask(*result.grid);
    const auto filter_mask =
        dilateMask(raw_mask, CrossSectionGrid::kWidth, CrossSectionGrid::kHeight,
                   config_.filter_dilation_cells);
    infer_timer.Stop();

    result.mask_image.data.resize(CrossSectionGrid::kPixels);
    for (size_t i = 0; i < CrossSectionGrid::kPixels; ++i) {
      result.mask_image.data[i] =
          result.grid->values[i] < 0.5f ? 127 : (raw_mask[i] ? 255 : 0);
    }

    std::vector<uint8_t> remove_flags(points_I.size(), 0);
    size_t target_count = 0;
    for (size_t i = 0; i < points_I.size(); ++i) {
      const int32_t cell = result.grid->point_cells[i];
      if (cell >= 0 && filter_mask[static_cast<size_t>(cell)]) {
        remove_flags[i] = 1;
        ++target_count;
      }
    }
    result.valid = true;

    result.kept_indices.reserve(points_I.size() - target_count);
    result.removed_indices.reserve(target_count);
    for (size_t i = 0; i < points_I.size(); ++i) {
      (remove_flags[i] ? result.removed_indices : result.kept_indices).push_back(i);
    }

    if (target_count == 0) return result;
    if (target_count >= points_I.size()) {
      LOG(W, "Semantic mask covers entire scan; preserving scan for this frame.");
      return result;
    }

    timing::Timer filter_timer("05d_semantic_filter");
    const size_t kept = points_I.size() - target_count;
    result.filtered = true;
    result.removed_count = target_count;
    result.kept_points_I.resize(kept);
    result.kept_intensities.reserve(kept);
    size_t kept_write = 0;
    for (size_t i = 0; i < points_I.size(); ++i) {
      if (remove_flags[i]) {
        result.removed_points_I.push_back(points_I[i]);
        continue;
      }
      result.kept_points_I[kept_write++] = points_I[i];
      result.kept_intensities.push_back(intensities(static_cast<Eigen::Index>(i)));
    }
    filter_timer.Stop();
  } catch (const std::exception& e) {
    LOG(W, "SemanticFilter skipped frame: " << e.what());
    result.valid = false;
    result.filtered = false;
    result.mask_image = emptyMaskImage();
  }
  return result;
}

}  // namespace bievr::tunnel
