#ifndef BIEVR_LIO_LS_OPTIMIZER_H_
#define BIEVR_LIO_LS_OPTIMIZER_H_

#include <unordered_map>
#include <vector>

#include "bievr_lio/bievr_map.h"
#include "bievr_lio/common.h"

namespace bievr {

using Matrix66 = Eigen::Matrix<double, 6, 6>;
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Row6 = Eigen::Matrix<double, 1, 6, Eigen::RowMajor>;

struct RegistrationConfig {
  double lm_init_lambda_factor = 1e-9;
  double rotation_epsilon = 1e-4;
  double transformation_epsilon = 1e-5;
  double huber_delta = 0.1;
  int max_iterations = 20;
  int lm_max_iterations = 20;
  bool lm_debug_print = false;
  bool img_residual = true;
  bool img_jacobian = true;
  double photo_scale = 0.002;
  // 0: COIN baseline | 1: grouped height residual | 2: grouped projected tangent-plane residual
  int optimization_mode = 0;
};

struct TunnelGroupingContext {
  bool enabled = false;
  V3 axis_world = V3::UnitX();
  V3 axis_origin_world = V3::Zero();
  V3 axis_lateral_world = V3::UnitY();
  double curvature = 0.0;
  double axial_angle_threshold_deg = 60.0;
  int min_axial_points = 20;
  double max_axial_weight = 10.0;
};

// Optional exact marginal IMU pose prior for gravity-preserving 4-DoF tightly-coupled residual
// optimization with strict 1/N point-count normalization (total frame weight = 1 / frame_sigma_m^2).
// Information matrix is in body-frame SE(3) right-perturbation tangent space [rot(3), trans(3)].
struct PosePriorTerm {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  bool enabled = false;
  bool gravity_preserving = true;            // true: 4-DoF subgroup; false: full 6-DoF
  Transform pose = Transform::Identity();
  Matrix66 information = Matrix66::Zero();
  V3 gravity_dir_world = V3(0.0, 0.0, 1.0);  // upward unit gravity direction in world frame
  double frame_sigma_m = 0.05;               // point-count-invariant per-frame metric scale [m]
};

// Single unified Huber-weighted Gauss-Newton accumulator (used across all registration modes).
struct Accumulator {
  int count = 0;
  int photo_count = 0;
  double error_sum = 0.0;
  Matrix66 H = Matrix66::Zero();
  Vector6 b = Vector6::Zero();
  // Unweighted (raw physical) translational information block for degeneracy diagnostics.
  M3 H_tt_raw = M3::Zero();
  double huber_delta = 0.1;

  inline void addResidual(double r, const Row6* J, double weight = 1.0) {
    const double abs_r = std::abs(r);
    const bool inlier = abs_r <= huber_delta;
    const double robust = inlier ? 1.0 : huber_delta / abs_r;
    error_sum += weight * (inlier ? 0.5 * r * r : huber_delta * (abs_r - 0.5 * huber_delta));
    if (J) {
      const Vector6 wJ = (weight * robust) * J->transpose();
      H.noalias() += wJ * (*J);
      b.noalias() += wJ * r;
      const V3 Jt = J->tail<3>().transpose();
      H_tt_raw.noalias() += robust * (Jt * Jt.transpose());
    }
  }

  inline void addGeometric(double r, const Row6* J, double weight = 1.0) {
    ++count;
    addResidual(r, J, weight);
  }

  inline void addPhotometric(double r, const Row6* J, double weight = 1.0) {
    ++photo_count;
    addResidual(r, J, weight);
  }

  inline void merge(const Accumulator& other) {
    count += other.count;
    photo_count += other.photo_count;
    error_sum += other.error_sum;
    H += other.H;
    b += other.b;
    H_tt_raw += other.H_tt_raw;
  }
};

class LsqRegistration {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  LsqRegistration(const BIEVRMap& map, const Pointcloud& source,
                  const RegistrationConfig& config = RegistrationConfig(),
                  const std::vector<double>* intensities = nullptr,
                  TunnelGroupingContext grouping = {},
                  PosePriorTerm prior = {});
  virtual ~LsqRegistration() = default;

  Transform computeTransformation(const Transform& T_W_I_init);

  int numEffectivePoints() const { return num_effective_points_; }
  int numPhotometricPoints() const { return num_photometric_points_; }
  int numAxialPoints() const { return num_axial_points_; }
  int numNonaxialPoints() const { return num_nonaxial_points_; }

  // Minimum eigenvalue of the 3x3 translational information block H_tt from the final iteration.
  double minTranslationEigenvalue() const { return min_translation_eigenvalue_; }
  bool isDegenerate(double min_eigenvalue) const {
    return num_effective_points_ == 0 || min_translation_eigenvalue_ < min_eigenvalue;
  }
  const Matrix66& lastInformation() const { return last_H_; }
  // Pure 6D BIEVR linearized normal equations (excluding IMU prior) evaluated at the converged pose.
  const Matrix66& lastLidarH() const { return last_lidar_H_; }
  const Vector6& lastLidarB() const { return last_lidar_b_; }
  // Unified voxel-aggregated 6x6 geometric pose information matrix in body-frame [rot, trans]
  // right-perturbation tangent space (matching GTSAM Pose3 PriorFactor).
  Matrix66 computePoseInformation(const Transform& T_W_I, double surface_sigma_m,
                                  double bearing_sigma_deg) const;

 private:
  struct FrozenGeoRow {
    size_t index = 0;
    const Voxel* voxel = nullptr;
    Point anchor_C = Point::Zero();
    double height = 0.0;
    double slope_x = 0.0;
    double slope_y = 0.0;
    double residual_scale = 1.0;  // Mode 1: 1.0; Mode 2: eta = 1 / normal_length (exact meters)
    double angular_weight = 1.0;  // Mode 1: 1.0; Mode 2: gamma^2 (axial) or 1-gamma^2 (non-axial)
    double group_weight = 1.0;    // Combined weight = w_group * angular_weight
  };

  struct FrozenPhotoRow {
    size_t index = 0;
    const Voxel* voxel = nullptr;
    Point anchor_C = Point::Zero();
    double value = 0.0;
    double slope_x = 0.0;
    double slope_y = 0.0;
  };

  bool isConverged(const Transform& delta) const;
  bool useTunnelFormulation() const {
    return grouping_.enabled && (config_.optimization_mode == 1 || config_.optimization_mode == 2);
  }

  double linearize(const Transform& T_W_I, Matrix66* H = nullptr, Vector6* b = nullptr);
  double linearizeBaseline(const Transform& T_W_I, Matrix66* H, Vector6* b);
  double linearizeTunnel(const Transform& T_W_I, Matrix66* H, Vector6* b);
  bool stepLm(Transform& x0, Transform& delta);

  RegistrationConfig config_;
  double lm_lambda_ = -1.0;
  const BIEVRMap& map_;
  const Pointcloud& points_j_;
  const std::vector<double>* intensities_j_ = nullptr;
  std::vector<M3> skew_points_j_;
  TunnelGroupingContext grouping_;
  PosePriorTerm prior_;

  bool converged_ = false;
  int num_effective_points_ = 0;
  int num_photometric_points_ = 0;
  int num_axial_points_ = 0;
  int num_nonaxial_points_ = 0;
  Matrix66 last_H_ = Matrix66::Zero();
  Matrix66 last_lidar_H_ = Matrix66::Zero();
  Vector6 last_lidar_b_ = Vector6::Zero();
  M3 last_H_tt_raw_ = M3::Zero();
  double min_translation_eigenvalue_ = 0.0;

  // Per-point orthogonal plane normal scale 1/|n| and 1/N frame weight frozen per outer iteration
  // so inner LM evaluations match the exact same smooth objective.
  std::vector<double> frozen_base_inv_n_;
  double frozen_base_point_weight_ = 1.0;

  struct Candidate {
    bool geometric = false;
    bool axial = false;
    FrozenGeoRow geo;
    bool photometric = false;
    FrozenPhotoRow photo;
  };

  std::vector<Candidate> candidates_;
  std::vector<FrozenGeoRow> frozen_geo_rows_;
  std::vector<FrozenPhotoRow> frozen_photo_rows_;
};

}  // namespace bievr

#endif  // BIEVR_LIO_LS_OPTIMIZER_H_
