#ifndef BIEVR_LIO_LIORF_BACKEND_H_
#define BIEVR_LIO_LIORF_BACKEND_H_

#include <memory>

#include "bievr_lio/inertial_backend.h"

namespace bievr {

// In-process GTSAM ISAM2 IMU-preintegration backend:
// - ImuFactor + BetweenFactor<ConstantBias> + PriorFactor<Pose3>
// - Periodic graph reset carrying marginal covariances of X, V, B
// - Unified 6x6 geometric LiDAR pose information (no per-axis or degeneracy hand-tuning)
// - Optional failure detection (velocity/bias divergence guard)
class LiorfBackend final : public InertialBackend {
 public:
  struct Config {
    // IMU continuous-time noise (configured via YAML, overridable per sensor)
    double acc_noise = 3.9939570888238808e-3;
    double gyro_noise = 1.5636343949698187e-3;
    double acc_bias_walk = 6.4356659353532566e-5;
    double gyro_bias_walk = 3.5640318696367613e-5;

    // Graph anchor & periodic reset
    unsigned reset_interval = 100;
    double prior_pose_sigma = 1e-2;
    double prior_velocity_sigma = 1e4;
    double prior_acc_bias_sigma = 1e-3;
    double prior_gyro_bias_sigma = 1e-3;
    double prior_gyro_z_bias_sigma = 0.02;

    // Unified voxel-aggregated 6x6 LiDAR covariance parameters (loose coupling)
    double lidar_surface_sigma_m = 0.7;
    double lidar_bearing_sigma_deg = 1.0;

    // Tightly-coupled gravity-preserving 4-DoF BIEVR residual fusion:
    //   - Frame-0 vertical-gravity ISAM2 anchor with 4-DoF X(0) gauge prior (tight_init_frames=1)
    //     or optional multi-frame LiDAR-IMU MAP initialization (tight_init_frames>=2)
    //   - Strict 1/N point-count-invariant per-frame metric scale (total weight = 1 / sigma_0^2)
    //   - Exact 4-DoF gravity-preserving subgroup restriction (zero LiDAR Roll/Pitch torque)
    //   - Exact 15x15 joint marginal prior across periodic graph resets
    bool tight_coupling = false;
    bool gravity_preserving = true;  // true: 4-DoF gravity-preserving projection; false: 6-DoF
    double tight_frame_sigma_m = 0.05;
    unsigned tight_init_frames = 1;

    // Optional heuristic divergence guard (disabled by default; non-finite guard is always active)
    bool failure_detection_enabled = false;
    double max_velocity_m_s = 30.0;
    double max_acc_bias = 1.0;
    double max_gyro_bias = 1.0;
  };

  explicit LiorfBackend(Config config);
  ~LiorfBackend() override;

  void setInitialInertialState(uint64_t stamp, const State& state, const V3& acc_bias,
                               const V3& gyro_bias, const V3& gravity_dir) override;

  BackendResult update(uint64_t stamp, const std::vector<ImuMeasurement>& imu,
                       const std::optional<Transform>& lidar_pose,
                       const std::optional<Eigen::Matrix<double, 6, 6>>& lidar_information,
                       const State& predicted_state, const ImuIntegratorPtr& imu_integrator,
                       size_t map_size) override;

  bool supportsTightCoupling() const override;
  PosePrior predictWithPrior(uint64_t stamp, const std::vector<ImuMeasurement>& imu,
                             const State& predicted_state) override;
  BackendResult updateWithResiduals(const std::optional<LinearizedResidualFactor>& lidar_factor,
                                    const State& predicted_state) override;

  // Direct initialization/inspection API for unit testing.
  bool initializeGraph(uint64_t stamp, const Transform& pose, const V3& velocity,
                       const V3& acc_bias, const V3& gyro_bias);
  bool isGraphInitialized() const;
  unsigned graphKey() const;
  V3 gravityWorld() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bievr

#endif  // BIEVR_LIO_LIORF_BACKEND_H_
