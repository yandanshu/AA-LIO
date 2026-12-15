#ifndef BIEVR_LIO_TUNNEL_AXIS_ESTIMATOR_H_
#define BIEVR_LIO_TUNNEL_AXIS_ESTIMATOR_H_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "bievr_lio/common.h"

namespace bievr::tunnel {

struct GradePlane {
  double grade = 0.0;
  double baseline_m = 0.0;
  V3 forward = V3::UnitX();
  V3 lateral = V3::UnitY();
};

// 2-parameter planar kinematic tangent field (psi, gamma) in the fitting frame.
struct KinematicField {
  V3 origin = V3::Zero();
  double psi = 0.0;
  double gamma = 0.0;
  double length_scale = 100.0;

  Eigen::Vector2d velocity(const V3& p) const;
  V3 direction(const V3& p) const;
  double curvature() const { return gamma / length_scale; }
};

struct OrientedPoint {
  V3 position = V3::Zero();
  V3 normal = V3::UnitZ();
  V3 eigenvalues = V3::Zero();
  int neighbors = 0;
};

struct AxisEstimatorConfig {
  std::string frame = "lidar";  // "lidar" | "vehicle"
  bool fit_on_slope_plane = true;
  double cylindrical_axial_spacing_m = 1.0;
  double cylindrical_angular_spacing_deg = 1.0;
  double axis_height_m = 2.0;
  double min_x_m = -100.0;
  double max_x_m = 100.0;
  double min_range_m = 2.0;
  double normal_radius_m = 0.6;
  int normal_min_neighbors = 10;
  double normal_min_horizontal = 0.2;
};

struct AxisEstimate {
  bool valid = false;
  V3 axis_W = V3::UnitX();    // Unit tunnel axis in world frame
  V3 axis_fit = V3::UnitX();  // Unit tunnel axis at origin of fitting frame
  Transform T_I_fit = Transform::Identity();
  Transform T_fit_axis = Transform::Identity();
  KinematicField field;
  std::optional<GradePlane> grade_plane;
  bool slope_fit_used = false;
  std::string status = "not estimated";

  Pointcloud sampled_before;
  Pointcloud sampled_after;
  size_t oriented_points = 0;
  size_t fit_iterations = 0;
  double cylindrical_ms = 0.0;
  double normal_ms = 0.0;
  double fit_ms = 0.0;
};

// Pure-Eigen + nanoflann + TBB tunnel axis estimator:
// 1. Optional trajectory slope-plane alignment
// 2. Cylindrical grid sampling
// 3. TBB-parallel nanoflann radius-search PCA normals
// 4. Generalized-eigenvalue init + Huber-LM 2-parameter kinematic field fit
class AxisEstimator {
 public:
  explicit AxisEstimator(AxisEstimatorConfig config);

  AxisEstimate estimate(const Pointcloud& scan_I, const Transform& T_W_I_init,
                        double scan_end_time_s, const std::map<uint64_t, State>& trajectory_states,
                        const Transform& T_I_L) const;

  // Exposed building blocks for unit testing and modular reuse.
  static std::optional<GradePlane> estimateGradePlane(
      const std::map<uint64_t, State>& states, double now_s);

  static void sampleCylindricalGrid(const Pointcloud& input, const AxisEstimatorConfig& cfg,
                                    Pointcloud& before, Pointcloud& after);

  static std::vector<OrientedPoint> estimateOrientedPoints(const Pointcloud& queries,
                                                           const Pointcloud& surface,
                                                           const AxisEstimatorConfig& cfg);

  static bool fitKinematicField(const std::vector<OrientedPoint>& points, const V3& origin,
                                KinematicField& field, size_t& iterations, std::string& status,
                                double length_scale = 100.0);

 private:
  AxisEstimatorConfig config_;
};

}  // namespace bievr::tunnel

#endif  // BIEVR_LIO_TUNNEL_AXIS_ESTIMATOR_H_
