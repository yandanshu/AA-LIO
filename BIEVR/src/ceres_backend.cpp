#include "bievr_lio/ceres_backend.h"

#include <ceres/ceres.h>

#include "bievr_lio/inertial_factor.h"
#include "bievr_lio/log++.h"
#include "bievr_lio/prior_factor.h"
#include "bievr_lio/utils.h"

namespace bievr {

CeresWindowBackend::CeresWindowBackend(Config config) : config_(config) {}

void CeresWindowBackend::setInitialInertialState(uint64_t stamp, const State& state,
                                                 const V3& acc_bias, const V3& gyro_bias,
                                                 const V3& gravity_dir) {
  acc_bias_ = acc_bias;
  gyro_bias_ = gyro_bias;
  gravity_dir_ = gravity_dir.normalized();
  addState(stamp, state.quat, state.p, state.v);
}

void CeresWindowBackend::addState(uint64_t time, const Quaternion& quat, const V3& p, const V3& v) {
  if (states_.find(time) != states_.end()) return;
  states_[time] = State{seq_counter_++, quat, p, v};

  const double oldest_s = nsToS(time) - config_.window_s;
  if (oldest_s < 0.0) return;
  const uint64_t oldest_ns = sToNs(oldest_s);
  for (auto it = states_.begin(); it != states_.end();) {
    if (it->first >= oldest_ns) break;
    integrators_.erase(it->first);
    it = states_.erase(it);
  }
}

void CeresWindowBackend::addIntegrator(const ImuIntegratorPtr& integrator) {
  if (!integrator) return;
  const uint64_t t_first = integrator->getFirstTime();
  if (states_.find(t_first) == states_.end()) return;
  integrators_[t_first] = integrator;
}

void CeresWindowBackend::optimize() {
  if (states_.empty() || integrators_.size() < config_.min_integrators) return;

  ceres::Problem problem;
  ceres::Solver::Options options;
  options.logging_type = ceres::SILENT;
  ceres::LossFunction* loss = new ceres::TrivialLoss();

  bool first = true;
  for (auto& kv : integrators_) {
    ImuIntegratorPtr& integrator = kv.second;
    const uint64_t t_i = integrator->getFirstTime();
    const uint64_t t_j = integrator->getLastTime();
    auto it_i = states_.find(t_i);
    auto it_j = states_.find(t_j);
    if (it_i == states_.end() || it_j == states_.end()) continue;

    State& si = it_i->second;
    State& sj = it_j->second;
    ceres::CostFunction* cost = new InertialFactor(integrator);
    problem.AddResidualBlock(cost, loss, si.quat.coeffs().data(), si.p.data(), si.v.data(),
                             sj.quat.coeffs().data(), sj.p.data(), sj.v.data(), acc_bias_.data(),
                             gyro_bias_.data(), gravity_dir_.data());
    problem.SetParameterBlockConstant(si.quat.coeffs().data());
    problem.SetParameterBlockConstant(sj.quat.coeffs().data());
    problem.SetParameterBlockConstant(si.p.data());
    problem.SetParameterBlockConstant(sj.p.data());
    if (first) {
      problem.SetParameterBlockConstant(si.v.data());
      first = false;
    }
  }

  ceres::CostFunction* prior_cost = new PriorFactor(gravity_dir_, config_.gravity_prior_weight);
  problem.AddResidualBlock(prior_cost, loss, gravity_dir_.data());
  problem.SetManifold(gravity_dir_.data(), new ceres::SphereManifold<3>());

  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
}

BackendResult CeresWindowBackend::update(
    uint64_t stamp, const std::vector<ImuMeasurement>& /*imu*/,
    const std::optional<Transform>& lidar_pose,
    const std::optional<Eigen::Matrix<double, 6, 6>>& /*lidar_information*/,
    const State& predicted_state, const ImuIntegratorPtr& imu_integrator, size_t map_size) {
  const Transform pose =
      lidar_pose ? *lidar_pose : Transform(predicted_state.quat, predicted_state.p);
  addState(stamp, pose.quaternion(), pose.translation(), predicted_state.v);
  if (map_size > config_.min_map_size) {
    addIntegrator(imu_integrator);
  }
  optimize();
  const V3 latest_v = states_.empty() ? predicted_state.v : states_.rbegin()->second.v;
  return BackendResult{pose, latest_v, acc_bias_, gyro_bias_, gravity_dir_, false};
}

}  // namespace bievr
