#ifndef BIEVR_LIO_INERTIAL_BACKEND_H_
#define BIEVR_LIO_INERTIAL_BACKEND_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "bievr_lio/common.h"
#include "bievr_lio/imu_integrator.h"

namespace bievr {

struct BackendResult {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Transform pose = Transform::Identity();
  V3 velocity = V3::Zero();
  V3 acc_bias = V3::Zero();
  V3 gyro_bias = V3::Zero();
  V3 gravity_dir = V3(0.0, 0.0, 1.0);
  bool reset_triggered = false;
};

// Exact marginal pose prior predicted by IMU preintegration in body-frame right-perturbation
// tangent space [rot(3), trans(3)] (matching GTSAM Pose3 local coordinates).
struct PosePrior {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  bool valid = false;
  Transform pose = Transform::Identity();
  Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Zero();
};

// Converged 6D BIEVR residual quadratic approximation at linearization_pose:
//   E(delta) = 0.5 * delta^T H delta + b^T delta + const  (H PSD, b = J^T W r).
struct LinearizedResidualFactor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Transform linearization_pose = Transform::Identity();
  Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
};

// Abstract backend owning pose/velocity/bias estimation from IMU + LiDAR observations.
class InertialBackend {
 public:
  virtual ~InertialBackend() = default;

  // Record the initial state produced during bias/map initialization.
  virtual void setInitialInertialState(uint64_t stamp, const State& state, const V3& acc_bias,
                                       const V3& gyro_bias, const V3& gravity_dir) = 0;

  // Loosely-coupled update: fuse IMU measurements and optional ICP pose + 6x6 information matrix.
  virtual BackendResult update(uint64_t stamp, const std::vector<ImuMeasurement>& imu,
                               const std::optional<Transform>& lidar_pose,
                               const std::optional<Eigen::Matrix<double, 6, 6>>& lidar_information,
                               const State& predicted_state,
                               const ImuIntegratorPtr& imu_integrator, size_t map_size) = 0;

  // Tightly-coupled 2-phase API (optional; returns false by default):
  //   1) predictWithPrior(): add ImuFactor + BiasWalk to graph and return exact marginal pose prior.
  //   2) updateWithResiduals(): commit converged 6D BIEVR residual quadratic factor (HessianFactor).
  virtual bool supportsTightCoupling() const { return false; }

  virtual PosePrior predictWithPrior(uint64_t /*stamp*/,
                                     const std::vector<ImuMeasurement>& /*imu*/,
                                     const State& /*predicted_state*/) {
    return PosePrior{};
  }

  virtual BackendResult updateWithResiduals(
      const std::optional<LinearizedResidualFactor>& /*lidar_factor*/,
      const State& predicted_state) {
    return BackendResult{Transform(predicted_state.quat, predicted_state.p), predicted_state.v,
                         V3::Zero(), V3::Zero(), V3(0.0, 0.0, 1.0), false};
  }
};

}  // namespace bievr

#endif  // BIEVR_LIO_INERTIAL_BACKEND_H_
