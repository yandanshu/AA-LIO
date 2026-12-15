#ifndef BIEVR_LIO_CERES_BACKEND_H_
#define BIEVR_LIO_CERES_BACKEND_H_

#include <map>

#include "bievr_lio/inertial_backend.h"

namespace bievr {

// Original COIN-BIEVR fixed-pose sliding-window inertial optimizer (Ceres),
// encapsulated cleanly as an optional ablation backend.
class CeresWindowBackend final : public InertialBackend {
 public:
  struct Config {
    double window_s = 10.0;
    size_t min_map_size = 100;
    size_t min_integrators = 5;
    double gravity_prior_weight = 5.0;
  };

  explicit CeresWindowBackend(Config config);
  ~CeresWindowBackend() override = default;

  void setInitialInertialState(uint64_t stamp, const State& state, const V3& acc_bias,
                               const V3& gyro_bias, const V3& gravity_dir) override;

  BackendResult update(uint64_t stamp, const std::vector<ImuMeasurement>& imu,
                       const std::optional<Transform>& lidar_pose,
                       const std::optional<Eigen::Matrix<double, 6, 6>>& lidar_information,
                       const State& predicted_state, const ImuIntegratorPtr& imu_integrator,
                       size_t map_size) override;

 private:
  void addState(uint64_t time, const Quaternion& quat, const V3& p, const V3& v);
  void addIntegrator(const ImuIntegratorPtr& integrator);
  void optimize();

  Config config_;
  std::map<uint64_t, State> states_;
  std::map<uint64_t, ImuIntegratorPtr> integrators_;
  size_t seq_counter_ = 0;
  V3 acc_bias_ = V3::Zero();
  V3 gyro_bias_ = V3::Zero();
  V3 gravity_dir_ = V3(0.0, 0.0, 1.0);
};

}  // namespace bievr

#endif  // BIEVR_LIO_CERES_BACKEND_H_
