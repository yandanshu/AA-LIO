#ifndef BIEVR_LIO_TUNNEL_SEMANTIC_FILTER_H_
#define BIEVR_LIO_TUNNEL_SEMANTIC_FILTER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "bievr_lio/common.h"
#include "bievr_lio/tunnel/cross_section_grid.h"

namespace bievr::tunnel {

struct SemanticFilterConfig {
  bool enabled = true;
  std::string model_path;
  int filter_dilation_cells = 0;
  bool curved_projection = true;
  double max_axial_range_m = 100.0;
  double max_curvature_inv_m = 0.02;  // Safety clamp R_min = 50 m
};

struct SemanticFilterResult {
  bool valid = false;
  bool filtered = false;  // true if kept_points_I holds a strict subset of input scan
  Pointcloud kept_points_I;
  Pointcloud removed_points_I;
  std::vector<size_t> kept_indices;
  std::vector<size_t> removed_indices;
  std::vector<double> kept_intensities;
  size_t removed_count = 0;
  std::optional<SectionBasis> section_basis;
  std::optional<CrossSectionGrid> grid;
  RasterImage mask_image;
};

// ONNX cross-section semantic segmentation and dynamic/foreground point filter.
class SemanticFilter {
 public:
  explicit SemanticFilter(SemanticFilterConfig config);
  ~SemanticFilter();

  // Predict foreground occupancy mask on a 3x128x256 cross-section grid.
  std::vector<uint8_t> predictMask(const CrossSectionGrid& grid) const;

  // Build cross-section grid, run segmentation, dilate if configured, and filter scan points.
  SemanticFilterResult filterScan(const Pointcloud& points_I, const IntensityView& intensities,
                                  const std::vector<double>& raw_reflectivity,
                                  const Transform& T_W_I, const V3& sensor_origin_W,
                                  const V3& axis_W, const V3& gravity_up_W,
                                  bool run_inference = true, double curvature = 0.0,
                                  double min_axial_m = 0.0, double max_axial_m = 0.0) const;

  static std::vector<uint8_t> dilateMask(const std::vector<uint8_t>& mask, int width, int height,
                                         int radius);

  static RasterImage emptyMaskImage();

 private:
  struct Impl;
  SemanticFilterConfig config_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bievr::tunnel

#endif  // BIEVR_LIO_TUNNEL_SEMANTIC_FILTER_H_
