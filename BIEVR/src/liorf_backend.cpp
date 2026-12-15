#include "bievr_lio/liorf_backend.h"

#include <ceres/ceres.h>
#include <ceres/manifold.h>
#include <ceres/rotation.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/PreintegrationParams.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LinearContainerFactor.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <exception>
#include <vector>

#include "bievr_lio/log++.h"

namespace bievr {
namespace {

using gtsam::symbol_shorthand::B;
using gtsam::symbol_shorthand::V;
using gtsam::symbol_shorthand::X;

gtsam::Pose3 toGtsam(const Transform& pose) {
  return gtsam::Pose3(gtsam::Rot3(pose.rotation()), gtsam::Point3(pose.translation()));
}

Transform fromGtsam(const gtsam::Pose3& pose) {
  return Transform(pose.rotation().matrix(), pose.translation());
}

gtsam::ISAM2Params makeIsamParams() {
  gtsam::ISAM2Params params;
  params.relinearizeThreshold = 0.1;
  params.relinearizeSkip = 1;
  return params;
}

// Ceres AutoDiff residual for multi-frame LiDAR-IMU MAP initialization (LIO-Livox style):
// Given fixed LiDAR poses (R_i, p_i), (R_j, p_j) and GTSAM preintegrated measurements
// (dR, dp, dv, dt, H_bias, sqrt_info), jointly solves for upward unit gravity direction g_dir_up,
// frame velocities (v_i, v_j), and IMU biases (ba, bg).
struct ImuInitIntervalCost {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Rotation R_i;
  V3 p_i;
  Rotation R_j;
  V3 p_j;
  Rotation dR;
  V3 dp;
  V3 dv;
  double dt;
  V3 ba_lin;
  V3 bg_lin;
  Eigen::Matrix<double, 9, 6> H_bias;  // rows: [rot(3), pos(3), vel(3)], cols: [ba(3), bg(3)]
  Eigen::Matrix<double, 9, 9> sqrt_info;

  template <typename T>
  bool operator()(const T* const g_dir_ptr, const T* const vi_ptr, const T* const vj_ptr,
                  const T* const ba_ptr, const T* const bg_ptr, T* residual_ptr) const {
    using Vec3T = Eigen::Matrix<T, 3, 1>;
    using Mat3T = Eigen::Matrix<T, 3, 3>;

    const Eigen::Map<const Vec3T> g_dir_up(g_dir_ptr);
    const Eigen::Map<const Vec3T> v_i(vi_ptr);
    const Eigen::Map<const Vec3T> v_j(vj_ptr);
    const Eigen::Map<const Vec3T> ba(ba_ptr);
    const Eigen::Map<const Vec3T> bg(bg_ptr);

    const Vec3T g_W = -T(kGMagnitude) * g_dir_up;
    const Vec3T dba = ba - ba_lin.cast<T>();
    const Vec3T dbg = bg - bg_lin.cast<T>();

    const Vec3T dtheta_bg = H_bias.block<3, 3>(0, 3).cast<T>() * dbg;
    Mat3T exp_dtheta;
    ceres::AngleAxisToRotationMatrix(dtheta_bg.data(), exp_dtheta.data());
    const Mat3T dR_corr = dR.cast<T>() * exp_dtheta;

    const Vec3T dp_corr = dp.cast<T>() + H_bias.block<3, 3>(3, 0).cast<T>() * dba +
                          H_bias.block<3, 3>(3, 3).cast<T>() * dbg;
    const Vec3T dv_corr = dv.cast<T>() + H_bias.block<3, 3>(6, 0).cast<T>() * dba +
                          H_bias.block<3, 3>(6, 3).cast<T>() * dbg;

    const Mat3T R_i_T = R_i.transpose().cast<T>();
    const Mat3T R_rel = (R_i.transpose() * R_j).cast<T>();
    const Mat3T R_err = dR_corr.transpose() * R_rel;
    Vec3T r_R;
    ceres::RotationMatrixToAngleAxis(R_err.data(), r_R.data());

    const T dt_t(dt);
    const Vec3T dp_world = p_j.cast<T>() - p_i.cast<T>();
    const Vec3T r_p =
        R_i_T * (dp_world - v_i * dt_t - T(0.5) * g_W * dt_t * dt_t) - dp_corr;
    const Vec3T r_v = R_i_T * (v_j - v_i - g_W * dt_t) - dv_corr;

    Eigen::Matrix<T, 9, 1> raw;
    raw.template segment<3>(0) = r_R;
    raw.template segment<3>(3) = r_p;
    raw.template segment<3>(6) = r_v;

    Eigen::Map<Eigen::Matrix<T, 9, 1>> res(residual_ptr);
    res = sqrt_info.cast<T>() * raw;
    return true;
  }
};

struct Vec3PriorCost {
  V3 prior;
  double inv_sigma;

  template <typename T>
  bool operator()(const T* const x, T* r) const {
    r[0] = (x[0] - T(prior.x())) * T(inv_sigma);
    r[1] = (x[1] - T(prior.y())) * T(inv_sigma);
    r[2] = (x[2] - T(prior.z())) * T(inv_sigma);
    return true;
  }
};

struct InitFrame {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  uint64_t stamp = 0;
  Transform pose = Transform::Identity();
  std::vector<ImuMeasurement> imu;
};

}  // namespace

struct LiorfBackend::Impl {
  explicit Impl(Config c) : config(c) {
    auto params = gtsam::PreintegrationParams::MakeSharedU(kGMagnitude);
    params->accelerometerCovariance =
        gtsam::Matrix3::Identity() * (c.acc_noise * c.acc_noise);
    params->gyroscopeCovariance =
        gtsam::Matrix3::Identity() * (c.gyro_noise * c.gyro_noise);
    params->integrationCovariance = gtsam::Matrix3::Identity() * 1e-8;
    preintegration_params = params;

    prior_pose_noise = gtsam::noiseModel::Isotropic::Sigma(6, c.prior_pose_sigma);
    prior_vel_noise = gtsam::noiseModel::Isotropic::Sigma(3, c.prior_velocity_sigma);
    gtsam::Vector6 bias_prior_sigmas;
    bias_prior_sigmas << c.prior_acc_bias_sigma, c.prior_acc_bias_sigma, c.prior_acc_bias_sigma,
        c.prior_gyro_bias_sigma, c.prior_gyro_bias_sigma, c.prior_gyro_z_bias_sigma;
    prior_bias_noise = gtsam::noiseModel::Diagonal::Sigmas(bias_prior_sigmas);

    bias_walk_sigmas << c.acc_bias_walk, c.acc_bias_walk, c.acc_bias_walk, c.gyro_bias_walk,
        c.gyro_bias_walk, c.gyro_bias_walk;

    optimizer = std::make_unique<gtsam::ISAM2>(makeIsamParams());
  }

  Config config;
  boost::shared_ptr<gtsam::PreintegrationParams> preintegration_params;
  gtsam::noiseModel::Base::shared_ptr prior_pose_noise;
  gtsam::noiseModel::Base::shared_ptr prior_vel_noise;
  gtsam::noiseModel::Base::shared_ptr prior_bias_noise;
  gtsam::Vector6 bias_walk_sigmas;

  std::unique_ptr<gtsam::ISAM2> optimizer;
  std::unique_ptr<gtsam::PreintegratedImuMeasurements> preintegrator;

  gtsam::NavState prev_state;
  gtsam::imuBias::ConstantBias prev_bias;
  uint64_t prev_stamp = 0;
  unsigned key = 0;
  bool graph_initialized = false;

  // Cached initial inertial parameters from BiasInitializer
  V3 init_acc_bias = V3::Zero();
  V3 init_gyro_bias = V3::Zero();
  V3 gravity_dir = V3(0.0, 0.0, 1.0);  // upward unit gravity direction in world frame

  // Pending 2-phase tight-coupling state between predictWithPrior() and updateWithResiduals().
  uint64_t pending_stamp = 0;
  unsigned pending_next_key = 0;
  bool pending_imu_ok = false;
  bool pending_has_imu_in_graph = false;
  std::vector<ImuMeasurement> pending_imu;
  std::vector<InitFrame> init_frames;

  static gtsam::noiseModel::Base::shared_ptr makePoseInformationNoise(
      const Eigen::Matrix<double, 6, 6>& info, const V3& gravity_dir_body) {
    // Symmetrize incoming 6x6 scan-to-map geometric information in body frame [rot(3), trans(3)].
    // Use tiny PSD floor (1e-2 -> 10 rad / 10 m uninformative prior along exact nullspaces).
    constexpr double kMinInfoFloor = 1e-2;
    gtsam::Matrix6 Lambda_raw = 0.5 * (info + info.transpose());
    Lambda_raw += kMinInfoFloor * gtsam::Matrix6::Identity();

    Eigen::LLT<gtsam::Matrix6> llt_raw(Lambda_raw);
    if (llt_raw.info() != Eigen::Success) {
      Eigen::SelfAdjointEigenSolver<gtsam::Matrix6> eig(Lambda_raw);
      if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
        return nullptr;
      }
      const gtsam::Vector6 evals = eig.eigenvalues().cwiseMax(kMinInfoFloor);
      Lambda_raw = eig.eigenvectors() * evals.asDiagonal() * eig.eigenvectors().transpose();
      Lambda_raw = 0.5 * (Lambda_raw + Lambda_raw.transpose());
      llt_raw.compute(Lambda_raw);
      if (llt_raw.info() != Eigen::Success) return nullptr;
    }

    // Exact 6x6 scan-to-map pose covariance Sigma = Lambda_raw^{-1}.
    // Extract exact marginal Yaw precision (around world gravity axis g_I, leaving the 2
    // gravity-observable tilt axes free for the accelerometer) and exact marginal 3D translation
    // precision Sigma_tt^{-1}, eliminating spurious lateral-to-yaw cross-torque when fused with
    // tight short-horizon IMU lateral constraints.
    const gtsam::Matrix6 Sigma = llt_raw.solve(gtsam::Matrix6::Identity());
    const Eigen::Matrix3d Sigma_rr = 0.5 * (Sigma.topLeftCorner<3, 3>() +
                                            Sigma.topLeftCorner<3, 3>().transpose());
    const Eigen::Matrix3d Sigma_tt = 0.5 * (Sigma.bottomRightCorner<3, 3>() +
                                            Sigma.bottomRightCorner<3, 3>().transpose());

    gtsam::Matrix6 Lambda = kMinInfoFloor * gtsam::Matrix6::Identity();

    if (gravity_dir_body.allFinite() && gravity_dir_body.norm() > 1e-6) {
      const V3 g_I = gravity_dir_body.normalized();
      const double var_yaw = g_I.transpose() * Sigma_rr * g_I;
      if (std::isfinite(var_yaw) && var_yaw > 1e-12) {
        const double info_yaw = std::max(0.0, 1.0 / var_yaw - kMinInfoFloor);
        Lambda.topLeftCorner<3, 3>() += info_yaw * (g_I * g_I.transpose());
      }
    } else {
      Eigen::LLT<Eigen::Matrix3d> llt_r(Sigma_rr);
      if (llt_r.info() == Eigen::Success) {
        Lambda.topLeftCorner<3, 3>() = llt_r.solve(Eigen::Matrix3d::Identity());
      }
    }

    Eigen::LLT<Eigen::Matrix3d> llt_t(Sigma_tt);
    if (llt_t.info() == Eigen::Success) {
      Lambda.bottomRightCorner<3, 3>() = llt_t.solve(Eigen::Matrix3d::Identity());
    }

    Lambda = 0.5 * (Lambda + Lambda.transpose());
    Eigen::LLT<gtsam::Matrix6> llt_out(Lambda);
    if (!Lambda.allFinite() || llt_out.info() != Eigen::Success) {
      return nullptr;
    }
    return gtsam::noiseModel::Gaussian::Information(Lambda);
  }

  bool failureDetected(const gtsam::Vector3& vel,
                       const gtsam::imuBias::ConstantBias& bias) const {
    if (!vel.allFinite() || !bias.accelerometer().allFinite() || !bias.gyroscope().allFinite()) {
      return true;
    }
    if (!config.failure_detection_enabled) return false;
    if (vel.norm() > config.max_velocity_m_s) {
      LOG(W, "LiorfBackend: large velocity (" << vel.norm() << " m/s), resetting graph.");
      return true;
    }
    if (bias.accelerometer().norm() > config.max_acc_bias ||
        bias.gyroscope().norm() > config.max_gyro_bias) {
      LOG(W, "LiorfBackend: large bias (|ba|=" << bias.accelerometer().norm()
                                              << ", |bg|=" << bias.gyroscope().norm()
                                              << "), resetting graph.");
      return true;
    }
    return false;
  }

  // Coordinate-free 4-DoF gauge prior on X(0) for tight coupling with fixed vertical gravity:
  // pins the 4 unobservable gauge DoFs (yaw around g_I and 3D translation) tightly at
  // prior_pose_sigma, while leaving the 2 gravity-observable tilt DoFs perpendicular to g_I
  // moderately free (0.10 rad ~ 5.7 deg) so ImuFactor can correct moving/turning-start
  // initial tilt errors on X(0) directly toward vertical gravity (0, 0, -g) without corrupting
  // gyro bias B(0).
  gtsam::noiseModel::Base::shared_ptr makeInitialPoseNoise(const Transform& pose) const {
    if (!config.tight_coupling) return prior_pose_noise;
    const V3 g_I = (pose.rotation().transpose() * gravity_dir).normalized();
    if (!g_I.allFinite()) return prior_pose_noise;

    constexpr double kInitialTiltSigmaRad = 0.10;
    const double info_gauge = 1.0 / (config.prior_pose_sigma * config.prior_pose_sigma);
    const double info_tilt = 1.0 / (kInitialTiltSigmaRad * kInitialTiltSigmaRad);

    const Eigen::Matrix3d P_yaw = g_I * g_I.transpose();
    const Eigen::Matrix3d P_tilt = Eigen::Matrix3d::Identity() - P_yaw;

    gtsam::Matrix6 info = gtsam::Matrix6::Zero();
    info.topLeftCorner<3, 3>() = info_gauge * P_yaw + info_tilt * P_tilt;
    info.bottomRightCorner<3, 3>() = info_gauge * Eigen::Matrix3d::Identity();
    info = 0.5 * (info + info.transpose());
    return gtsam::noiseModel::Gaussian::Information(info);
  }

  bool initializeGraph(uint64_t stamp, const Transform& pose, const V3& velocity,
                       const V3& acc_bias, const V3& gyro_bias) {
    if (!stamp || !pose.matrix().allFinite() || !velocity.allFinite() || !acc_bias.allFinite() ||
        !gyro_bias.allFinite()) {
      return false;
    }
    optimizer = std::make_unique<gtsam::ISAM2>(makeIsamParams());
    prev_state = gtsam::NavState(toGtsam(pose), velocity);
    prev_bias = gtsam::imuBias::ConstantBias(acc_bias, gyro_bias);

    gtsam::NonlinearFactorGraph factors;
    gtsam::Values values;
    factors.add(gtsam::PriorFactor<gtsam::Pose3>(X(0), prev_state.pose(),
                                                 makeInitialPoseNoise(pose)));
    factors.add(gtsam::PriorFactor<gtsam::Vector3>(V(0), velocity, prior_vel_noise));
    factors.add(gtsam::PriorFactor<gtsam::imuBias::ConstantBias>(B(0), prev_bias, prior_bias_noise));

    values.insert(X(0), prev_state.pose());
    values.insert(V(0), velocity);
    values.insert(B(0), prev_bias);
    optimizer->update(factors, values);

    preintegrator =
        std::make_unique<gtsam::PreintegratedImuMeasurements>(preintegration_params, prev_bias);
    prev_stamp = stamp;
    key = 0;
    graph_initialized = true;
    return true;
  }

  // Exact 15x15 joint marginal reset on (X, V, B) using a ternary HessianFactor so
  // pose-velocity-bias cross-covariances are preserved across periodic graph resets.
  void resetGraphPreservingMarginals() {
    bool joint_ok = false;
    Eigen::Matrix<double, 15, 15> info = Eigen::Matrix<double, 15, 15>::Zero();

    try {
      const gtsam::Values est = optimizer->calculateEstimate();
      const gtsam::KeyVector keys{X(key), V(key), B(key)};
      gtsam::Marginals marginals(optimizer->getFactorsUnsafe(), est, gtsam::Marginals::QR);
      const gtsam::JointMarginal jm = marginals.jointMarginalInformation(keys);

      info.block<6, 6>(0, 0) = jm(X(key), X(key));
      info.block<6, 3>(0, 6) = jm(X(key), V(key));
      info.block<6, 6>(0, 9) = jm(X(key), B(key));
      info.block<3, 6>(6, 0) = jm(V(key), X(key));
      info.block<3, 3>(6, 6) = jm(V(key), V(key));
      info.block<3, 6>(6, 9) = jm(V(key), B(key));
      info.block<6, 6>(9, 0) = jm(B(key), X(key));
      info.block<6, 3>(9, 6) = jm(B(key), V(key));
      info.block<6, 6>(9, 9) = jm(B(key), B(key));
      info = 0.5 * (info + info.transpose());

      if (info.allFinite()) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 15, 15>> eig(info);
        if (eig.info() == Eigen::Success && eig.eigenvalues().allFinite()) {
          const Eigen::Matrix<double, 15, 1> evals = eig.eigenvalues().cwiseMax(1e-6);
          info = eig.eigenvectors() * evals.asDiagonal() * eig.eigenvectors().transpose();
          info = 0.5 * (info + info.transpose());
          joint_ok = info.allFinite();
        }
      }
    } catch (const std::exception& e) {
      LOG(W, "LiorfBackend: joint marginal reset fallback (" << e.what() << ").");
      joint_ok = false;
    }

    gtsam::Matrix6 cov_pose_fb;
    gtsam::Matrix3 cov_vel_fb;
    gtsam::Matrix6 cov_bias_fb;
    if (!joint_ok) {
      cov_pose_fb = optimizer->marginalCovariance(X(key));
      cov_vel_fb = optimizer->marginalCovariance(V(key));
      cov_bias_fb = optimizer->marginalCovariance(B(key));
    }

    optimizer = std::make_unique<gtsam::ISAM2>(makeIsamParams());
    gtsam::NonlinearFactorGraph factors;
    gtsam::Values values;
    values.insert(X(0), prev_state.pose());
    values.insert(V(0), prev_state.v());
    values.insert(B(0), prev_bias);

    if (joint_ok) {
      const gtsam::HessianFactor hf(
          X(0), V(0), B(0),
          info.block<6, 6>(0, 0), info.block<6, 3>(0, 6), info.block<6, 6>(0, 9),
          gtsam::Vector6::Zero(),
          info.block<3, 3>(6, 6), info.block<3, 6>(6, 9),
          gtsam::Vector3::Zero(),
          info.block<6, 6>(9, 9), gtsam::Vector6::Zero(), 0.0);
      factors.add(gtsam::LinearContainerFactor(hf, values));
    } else {
      factors.add(gtsam::PriorFactor<gtsam::Pose3>(
          X(0), prev_state.pose(), gtsam::noiseModel::Gaussian::Covariance(cov_pose_fb)));
      factors.add(gtsam::PriorFactor<gtsam::Vector3>(
          V(0), prev_state.v(), gtsam::noiseModel::Gaussian::Covariance(cov_vel_fb)));
      factors.add(gtsam::PriorFactor<gtsam::imuBias::ConstantBias>(
          B(0), prev_bias, gtsam::noiseModel::Gaussian::Covariance(cov_bias_fb)));
    }

    optimizer->update(factors, values);
    key = 0;
  }

  // Multi-frame LiDAR-IMU MAP initialization (LIO-Livox style):
  // Solves jointly for world-frame gravity direction (on S^2), frame velocities, ba, and bg
  // over the cached pure-LiDAR odometry window, then configures PreintegrationParams::n_gravity.
  bool tryMapInitialization(V3& out_vel_last, V3& out_ba, V3& out_bg, V3& out_gravity_dir) {
    const size_t M = init_frames.size();
    if (M < 2) return false;

    // Initial finite-difference velocities and world-frame gravity estimate.
    std::vector<V3> vel(M, V3::Zero());
    V3 acc_world_sum = V3::Zero();
    int acc_count = 0;
    for (size_t k = 1; k < M; ++k) {
      const double dt = static_cast<double>(init_frames[k].stamp - init_frames[k - 1].stamp) * 1e-9;
      if (dt > 1e-4) {
        vel[k] = (init_frames[k].pose.translation() - init_frames[k - 1].pose.translation()) / dt;
      }
      for (const auto& s : init_frames[k].imu) {
        if (s.stamp <= init_frames[k - 1].stamp || s.stamp > init_frames[k].stamp) continue;
        if (!s.acc.allFinite()) continue;
        acc_world_sum += init_frames[k - 1].pose.rotation() * s.acc;
        ++acc_count;
      }
    }
    vel[0] = vel[1];

    V3 g_dir_up = (acc_count > 0 && acc_world_sum.norm() > 1e-3)
                      ? acc_world_sum.normalized()
                      : gravity_dir.normalized();
    V3 ba = init_acc_bias;
    V3 bg = init_gyro_bias;

    // Two outer re-preintegration iterations for exact bias linearization.
    for (int outer = 0; outer < 2; ++outer) {
      ceres::Problem problem;
      problem.AddParameterBlock(g_dir_up.data(), 3, new ceres::SphereManifold<3>());
      problem.AddParameterBlock(ba.data(), 3);
      problem.AddParameterBlock(bg.data(), 3);
      for (size_t k = 0; k < M; ++k) {
        problem.AddParameterBlock(vel[k].data(), 3);
      }

      const double ba_sigma = std::max(0.1, config.prior_acc_bias_sigma);
      const double bg_sigma = std::max(0.05, config.prior_gyro_bias_sigma);
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<Vec3PriorCost, 3, 3>(
              new Vec3PriorCost{init_acc_bias, 1.0 / ba_sigma}),
          nullptr, ba.data());
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<Vec3PriorCost, 3, 3>(
              new Vec3PriorCost{init_gyro_bias, 1.0 / bg_sigma}),
          nullptr, bg.data());

      int valid_intervals = 0;
      const gtsam::imuBias::ConstantBias bias_lin(ba, bg);
      for (size_t k = 1; k < M; ++k) {
        const uint64_t t_prev = init_frames[k - 1].stamp;
        const uint64_t t_curr = init_frames[k].stamp;
        if (t_curr <= t_prev || init_frames[k].imu.empty()) continue;

        gtsam::PreintegratedImuMeasurements pim(preintegration_params, bias_lin);
        uint64_t last = t_prev;
        bool ok = true;
        for (const auto& sample : init_frames[k].imu) {
          if (sample.stamp <= last || sample.stamp > t_curr) continue;
          if (!sample.acc.allFinite() || !sample.gyro.allFinite()) {
            ok = false;
            break;
          }
          const double dt = static_cast<double>(sample.stamp - last) * 1e-9;
          pim.integrateMeasurement(sample.acc, sample.gyro, dt);
          last = sample.stamp;
        }
        if (!ok || last != t_curr || pim.deltaTij() <= 1e-4) continue;

        gtsam::Matrix96 H_bias;
        pim.biasCorrectedDelta(bias_lin, H_bias);

        Eigen::Matrix<double, 9, 9> cov = pim.preintMeasCov();
        cov = 0.5 * (cov + cov.transpose()) + 1e-9 * Eigen::Matrix<double, 9, 9>::Identity();
        Eigen::LLT<Eigen::Matrix<double, 9, 9>> llt_cov(cov);
        if (llt_cov.info() != Eigen::Success) continue;
        const Eigen::Matrix<double, 9, 9> info =
            llt_cov.solve(Eigen::Matrix<double, 9, 9>::Identity());
        Eigen::LLT<Eigen::Matrix<double, 9, 9>> llt_info(0.5 * (info + info.transpose()));
        if (llt_info.info() != Eigen::Success) continue;

        auto* cost = new ImuInitIntervalCost();
        cost->R_i = init_frames[k - 1].pose.rotation();
        cost->p_i = init_frames[k - 1].pose.translation();
        cost->R_j = init_frames[k].pose.rotation();
        cost->p_j = init_frames[k].pose.translation();
        cost->dR = pim.deltaRij().matrix();
        cost->dp = pim.deltaPij();
        cost->dv = pim.deltaVij();
        cost->dt = pim.deltaTij();
        cost->ba_lin = ba;
        cost->bg_lin = bg;
        cost->H_bias = H_bias;
        cost->sqrt_info = llt_info.matrixU();  // U^T U = info

        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<ImuInitIntervalCost, 9, 3, 3, 3, 3, 3>(cost), nullptr,
            g_dir_up.data(), vel[k - 1].data(), vel[k].data(), ba.data(), bg.data());
        ++valid_intervals;
      }

      if (valid_intervals < 1) return false;

      ceres::Solver::Options options;
      options.linear_solver_type = ceres::DENSE_QR;
      options.max_num_iterations = 30;
      options.logging_type = ceres::SILENT;
      ceres::Solver::Summary summary;
      ceres::Solve(options, &problem, &summary);
      g_dir_up.normalize();
    }

    if (!g_dir_up.allFinite() || !vel.back().allFinite() || !ba.allFinite() || !bg.allFinite() ||
        ba.norm() > 1.0 || bg.norm() > 0.5) {
      LOG(W, "LiorfBackend: MAP init rejected (|ba|=" << ba.norm() << ", |bg|=" << bg.norm()
                                                      << "); using fallback.");
      return false;
    }

    out_vel_last = vel.back();
    out_ba = ba;
    out_bg = bg;
    out_gravity_dir = g_dir_up.normalized();
    return true;
  }
};

LiorfBackend::LiorfBackend(Config config) : impl_(std::make_unique<Impl>(config)) {}
LiorfBackend::~LiorfBackend() = default;

void LiorfBackend::setInitialInertialState(uint64_t /*stamp*/, const State& /*state*/,
                                           const V3& acc_bias, const V3& gyro_bias,
                                           const V3& gravity_dir) {
  impl_->init_acc_bias = acc_bias;
  impl_->init_gyro_bias = gyro_bias;
  impl_->gravity_dir = gravity_dir.normalized();
  impl_->preintegration_params->n_gravity = -kGMagnitude * impl_->gravity_dir;
}

bool LiorfBackend::initializeGraph(uint64_t stamp, const Transform& pose, const V3& velocity,
                                   const V3& acc_bias, const V3& gyro_bias) {
  return impl_->initializeGraph(stamp, pose, velocity, acc_bias, gyro_bias);
}

bool LiorfBackend::isGraphInitialized() const { return impl_->graph_initialized; }

unsigned LiorfBackend::graphKey() const { return impl_->key; }

V3 LiorfBackend::gravityWorld() const { return impl_->preintegration_params->n_gravity; }

BackendResult LiorfBackend::update(
    uint64_t stamp, const std::vector<ImuMeasurement>& imu,
    const std::optional<Transform>& lidar_pose,
    const std::optional<Eigen::Matrix<double, 6, 6>>& lidar_information,
    const State& predicted_state, const ImuIntegratorPtr& /*imu_integrator*/, size_t /*map_size*/) {
  auto& p = *impl_;
  const Transform fallback_pose =
      lidar_pose ? *lidar_pose : Transform(predicted_state.quat, predicted_state.p);

  // Anchor the factor graph on the first completed LiDAR scan (matches LIORF odometryHandler).
  if (!p.graph_initialized) {
    p.initializeGraph(stamp, fallback_pose, V3::Zero(), p.init_acc_bias, p.init_gyro_bias);
    return BackendResult{fallback_pose, V3::Zero(), p.init_acc_bias, p.init_gyro_bias,
                         p.gravity_dir, false};
  }

  // Periodic graph reset for bounded solve time (matches LIORF key == 100).
  if (p.key >= p.config.reset_interval) {
    p.resetGraphPreservingMarginals();
  }

  // Integrate IMU measurements strictly between prev_stamp and stamp.
  bool imu_ok = stamp > p.prev_stamp && !imu.empty();
  if (imu_ok) {
    uint64_t last = p.prev_stamp;
    for (const auto& sample : imu) {
      if (sample.stamp <= last || sample.stamp > stamp) continue;
      if (!sample.acc.allFinite() || !sample.gyro.allFinite()) {
        imu_ok = false;
        break;
      }
      const double dt = static_cast<double>(sample.stamp - last) * 1e-9;
      p.preintegrator->integrateMeasurement(sample.acc, sample.gyro, dt);
      last = sample.stamp;
    }
    if (last != stamp || p.preintegrator->deltaTij() <= 0.0) {
      imu_ok = false;
    }
  }

  if (!imu_ok) {
    LOG(W, "LiorfBackend: invalid IMU interval; re-anchoring graph at current pose.");
    p.initializeGraph(stamp, fallback_pose, predicted_state.v, p.prev_bias.accelerometer(),
                      p.prev_bias.gyroscope());
    return BackendResult{fallback_pose,
                         predicted_state.v,
                         p.prev_bias.accelerometer(),
                         p.prev_bias.gyroscope(),
                         p.gravity_dir,
                         true};
  }

  const unsigned next = p.key + 1;
  gtsam::NonlinearFactorGraph factors;
  gtsam::Values values;

  factors.add(gtsam::ImuFactor(X(p.key), V(p.key), X(next), V(next), B(p.key), *p.preintegrator));
  const double dt_sqrt = std::sqrt(p.preintegrator->deltaTij());
  factors.add(gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>(
      B(p.key), B(next), gtsam::imuBias::ConstantBias(),
      gtsam::noiseModel::Diagonal::Sigmas(dt_sqrt * p.bias_walk_sigmas)));

  if (lidar_pose && lidar_pose->matrix().allFinite() && lidar_information &&
      lidar_information->allFinite()) {
    const V3 g_I = lidar_pose->rotation().transpose() * p.gravity_dir;
    if (auto pose_noise = Impl::makePoseInformationNoise(*lidar_information, g_I)) {
      factors.add(gtsam::PriorFactor<gtsam::Pose3>(X(next), toGtsam(*lidar_pose), pose_noise));
    }
  }

  const gtsam::NavState predicted = p.preintegrator->predict(p.prev_state, p.prev_bias);
  values.insert(X(next), predicted.pose());
  values.insert(V(next), predicted.v());
  values.insert(B(next), p.prev_bias);

  p.optimizer->update(factors, values);
  p.optimizer->update();

  const gtsam::Values estimate = p.optimizer->calculateEstimate();
  const auto& est_pose = estimate.at<gtsam::Pose3>(X(next));
  const auto& est_vel = estimate.at<gtsam::Vector3>(V(next));
  const auto& est_bias = estimate.at<gtsam::imuBias::ConstantBias>(B(next));

  if (!est_pose.translation().allFinite() || p.failureDetected(est_vel, est_bias)) {
    V3 safe_vel = V3::Zero();
    const double dt_s = p.preintegrator->deltaTij();
    if (dt_s > 1e-4 && fallback_pose.translation().allFinite() &&
        p.prev_state.t().allFinite()) {
      const V3 fd_vel = (fallback_pose.translation() - p.prev_state.t()) / dt_s;
      if (fd_vel.allFinite()) {
        const double max_v = std::max(1.0, p.config.max_velocity_m_s);
        safe_vel = fd_vel.norm() > max_v ? (fd_vel.normalized() * max_v) : fd_vel;
      }
    }
    const V3 safe_ba =
        (p.prev_bias.accelerometer().allFinite() &&
         p.prev_bias.accelerometer().norm() <= p.config.max_acc_bias)
            ? p.prev_bias.accelerometer()
            : p.init_acc_bias;
    const V3 safe_bg =
        (p.prev_bias.gyroscope().allFinite() &&
         p.prev_bias.gyroscope().norm() <= p.config.max_gyro_bias)
            ? p.prev_bias.gyroscope()
            : p.init_gyro_bias;
    p.initializeGraph(stamp, fallback_pose, safe_vel, safe_ba, safe_bg);
    return BackendResult{fallback_pose, safe_vel, safe_ba, safe_bg, p.gravity_dir, true};
  }

  p.prev_state = gtsam::NavState(est_pose, est_vel);
  p.prev_bias = est_bias;
  p.prev_stamp = stamp;
  p.key = next;
  p.preintegrator->resetIntegrationAndSetBias(est_bias);

  return BackendResult{fromGtsam(est_pose),
                       est_vel,
                       est_bias.accelerometer(),
                       est_bias.gyroscope(),
                       p.gravity_dir,
                       false};
}

bool LiorfBackend::supportsTightCoupling() const { return impl_->config.tight_coupling; }

PosePrior LiorfBackend::predictWithPrior(uint64_t stamp, const std::vector<ImuMeasurement>& imu,
                                         const State& /*predicted_state*/) {
  auto& p = *impl_;
  p.pending_stamp = stamp;
  p.pending_imu_ok = false;
  p.pending_has_imu_in_graph = false;

  if (!p.graph_initialized) {
    // Cache raw IMU batch for multi-frame MAP initialization once enough pure-LiDAR frames arrive.
    p.pending_imu = imu;
    return PosePrior{};
  }

  // Periodic graph reset preserving exact 15x15 (X, V, B) joint marginal before adding new IMU.
  if (p.key >= p.config.reset_interval) {
    p.resetGraphPreservingMarginals();
  }

  bool imu_ok = stamp > p.prev_stamp && !imu.empty();
  if (imu_ok) {
    uint64_t last = p.prev_stamp;
    for (const auto& sample : imu) {
      if (sample.stamp <= last || sample.stamp > stamp) continue;
      if (!sample.acc.allFinite() || !sample.gyro.allFinite()) {
        imu_ok = false;
        break;
      }
      const double dt = static_cast<double>(sample.stamp - last) * 1e-9;
      p.preintegrator->integrateMeasurement(sample.acc, sample.gyro, dt);
      last = sample.stamp;
    }
    if (last != stamp || p.preintegrator->deltaTij() <= 0.0) {
      imu_ok = false;
    }
  }

  if (!imu_ok) {
    return PosePrior{};
  }

  const unsigned next = p.key + 1;
  gtsam::NonlinearFactorGraph imu_factors;
  gtsam::Values imu_values;
  imu_factors.add(
      gtsam::ImuFactor(X(p.key), V(p.key), X(next), V(next), B(p.key), *p.preintegrator));
  const double dt_sqrt = std::sqrt(p.preintegrator->deltaTij());
  imu_factors.add(gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>(
      B(p.key), B(next), gtsam::imuBias::ConstantBias(),
      gtsam::noiseModel::Diagonal::Sigmas(dt_sqrt * p.bias_walk_sigmas)));

  const gtsam::NavState predicted = p.preintegrator->predict(p.prev_state, p.prev_bias);
  imu_values.insert(X(next), predicted.pose());
  imu_values.insert(V(next), predicted.v());
  imu_values.insert(B(next), p.prev_bias);

  p.optimizer->update(imu_factors, imu_values);
  p.pending_next_key = next;
  p.pending_imu_ok = true;
  p.pending_has_imu_in_graph = true;

  // Exact marginal prior on X(next) given all past observations and current IMU preintegration.
  const gtsam::Pose3 est_pred = p.optimizer->calculateEstimate<gtsam::Pose3>(X(next));
  gtsam::Matrix6 cov_X = p.optimizer->marginalCovariance(X(next));
  cov_X = 0.5 * (cov_X + cov_X.transpose());
  if (!est_pred.translation().allFinite() || !cov_X.allFinite()) {
    return PosePrior{};
  }

  // Exact 4-DoF marginal prior on the gravity-preserving subgroup P_f = [g_I, I_3] so
  // LsqRegistration's 4-DoF MAP objective matches ISAM2's exact marginalization over Roll/Pitch:
  //   min_{u_a} 0.5 [u_f; u_a]^T Sigma_X^{-1} [u_f; u_a] = 0.5 u_f^T (P_f^T Sigma_X P_f)^{-1} u_f.
  const V3 g_I = (est_pred.rotation().matrix().transpose() * p.gravity_dir).normalized();
  Eigen::Matrix<double, 6, 4> P_f = Eigen::Matrix<double, 6, 4>::Zero();
  P_f.block<3, 1>(0, 0) = g_I;
  P_f.block<3, 3>(3, 1) = M3::Identity();

  Eigen::Matrix4d cov_4 = P_f.transpose() * cov_X * P_f;
  cov_4 = 0.5 * (cov_4 + cov_4.transpose());
  Eigen::Matrix4d Lambda_4 = Eigen::Matrix4d::Zero();
  Eigen::LLT<Eigen::Matrix4d> llt4(cov_4);
  if (llt4.info() == Eigen::Success) {
    Lambda_4 = llt4.solve(Eigen::Matrix4d::Identity());
  } else {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eig(cov_4);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
      return PosePrior{};
    }
    const Eigen::Vector4d inv_evals = eig.eigenvalues().unaryExpr([](double ev) {
      return (ev > 1e-12) ? (1.0 / ev) : 0.0;
    });
    Lambda_4 = eig.eigenvectors() * inv_evals.asDiagonal() * eig.eigenvectors().transpose();
  }
  gtsam::Matrix6 Lambda_prior = P_f * Lambda_4 * P_f.transpose();
  Lambda_prior = 0.5 * (Lambda_prior + Lambda_prior.transpose());
  if (!Lambda_prior.allFinite()) {
    return PosePrior{};
  }

  return PosePrior{true, fromGtsam(est_pred), Lambda_prior};
}

BackendResult LiorfBackend::updateWithResiduals(
    const std::optional<LinearizedResidualFactor>& lidar_factor, const State& predicted_state) {
  auto& p = *impl_;
  const uint64_t stamp = p.pending_stamp;
  const Transform fallback_pose = lidar_factor ? lidar_factor->linearization_pose
                                               : Transform(predicted_state.quat, predicted_state.p);

  if (!p.graph_initialized) {
    const unsigned target_frames = std::max(1u, p.config.tight_init_frames);
    p.init_frames.push_back(InitFrame{stamp, fallback_pose, std::move(p.pending_imu)});
    p.pending_imu.clear();

    V3 fd_vel = V3::Zero();
    if (p.init_frames.size() >= 2) {
      const auto& prev_f = p.init_frames[p.init_frames.size() - 2];
      const double dt = static_cast<double>(stamp - prev_f.stamp) * 1e-9;
      if (dt > 1e-4) {
        fd_vel = (fallback_pose.translation() - prev_f.pose.translation()) / dt;
      }
    }

    if (p.init_frames.size() < target_frames) {
      return BackendResult{fallback_pose, fd_vel, p.init_acc_bias, p.init_gyro_bias,
                           p.gravity_dir, false};
    }

    V3 init_vel = fd_vel;
    V3 init_ba = p.init_acc_bias;
    V3 init_bg = p.init_gyro_bias;
    V3 init_g_dir = p.gravity_dir;
    if (target_frames >= 2 && p.tryMapInitialization(init_vel, init_ba, init_bg, init_g_dir)) {
      const double tilt_deg =
          std::acos(std::clamp(init_g_dir.dot(p.gravity_dir), -1.0, 1.0)) * (180.0 / M_PI);
      p.gravity_dir = init_g_dir;
      p.preintegration_params->n_gravity = -kGMagnitude * p.gravity_dir;
      LOG(I, "LiorfBackend MAP init (" << p.init_frames.size() << " frames): tilt_corr=" << tilt_deg
                                       << " deg, g_W=" << p.preintegration_params->n_gravity.transpose()
                                       << ", v=" << init_vel.transpose()
                                       << ", ba=" << init_ba.transpose()
                                       << ", bg=" << init_bg.transpose());
    }

    p.init_frames.clear();
    p.initializeGraph(stamp, fallback_pose, init_vel, init_ba, init_bg);
    return BackendResult{fallback_pose, init_vel, init_ba, init_bg, p.gravity_dir, false};
  }

  if (!p.pending_imu_ok || !p.pending_has_imu_in_graph) {
    LOG(W, "LiorfBackend: invalid IMU interval in tight coupling; re-anchoring graph.");
    p.initializeGraph(stamp, fallback_pose, predicted_state.v, p.prev_bias.accelerometer(),
                      p.prev_bias.gyroscope());
    return BackendResult{fallback_pose,
                         predicted_state.v,
                         p.prev_bias.accelerometer(),
                         p.prev_bias.gyroscope(),
                         p.gravity_dir,
                         true};
  }

  const unsigned next = p.pending_next_key;
  p.pending_has_imu_in_graph = false;

  if (lidar_factor && lidar_factor->linearization_pose.matrix().allFinite() &&
      lidar_factor->H.allFinite() && lidar_factor->b.allFinite()) {
    // Enforce exact symmetric positive semidefiniteness on the 6D linearized BIEVR Hessian H_L.
    gtsam::Matrix6 H_sym = 0.5 * (lidar_factor->H + lidar_factor->H.transpose());
    Eigen::SelfAdjointEigenSolver<gtsam::Matrix6> eig(H_sym);
    if (eig.info() == Eigen::Success && eig.eigenvalues().allFinite()) {
      const gtsam::Vector6 evals = eig.eigenvalues().cwiseMax(0.0);
      if (evals.maxCoeff() > 1e-12) {
        H_sym = eig.eigenvectors() * evals.asDiagonal() * eig.eigenvectors().transpose();
        H_sym = 0.5 * (H_sym + H_sym.transpose());
        // GTSAM HessianFactor energy: 0.5 * dx^T G dx - dx^T g + 0.5 * f.
        // Our normal equation: H_L * dx = -b_L  =>  G = H_L, g = -b_L.
        const gtsam::Vector6 g = -lidar_factor->b;
        const gtsam::Matrix6 H_reg = H_sym + 1e-6 * gtsam::Matrix6::Identity();
        const double f = std::max(0.0, double(g.dot(H_reg.ldlt().solve(g))));

        const gtsam::HessianFactor hf(X(next), H_sym, g, f);
        gtsam::Values lin_pt;
        lin_pt.insert(X(next), toGtsam(lidar_factor->linearization_pose));
        gtsam::NonlinearFactorGraph lidar_factors;
        lidar_factors.add(gtsam::LinearContainerFactor(hf, lin_pt));
        p.optimizer->update(lidar_factors);
        p.optimizer->update();
      }
    }
  }

  const gtsam::Values estimate = p.optimizer->calculateEstimate();
  const auto& est_pose = estimate.at<gtsam::Pose3>(X(next));
  const auto& est_vel = estimate.at<gtsam::Vector3>(V(next));
  const auto& est_bias = estimate.at<gtsam::imuBias::ConstantBias>(B(next));

  if (!est_pose.translation().allFinite() || p.failureDetected(est_vel, est_bias)) {
    V3 safe_vel = V3::Zero();
    const double dt_s = p.preintegrator->deltaTij();
    if (dt_s > 1e-4 && fallback_pose.translation().allFinite() &&
        p.prev_state.t().allFinite()) {
      const V3 fd_vel = (fallback_pose.translation() - p.prev_state.t()) / dt_s;
      if (fd_vel.allFinite()) {
        const double max_v = std::max(1.0, p.config.max_velocity_m_s);
        safe_vel = fd_vel.norm() > max_v ? (fd_vel.normalized() * max_v) : fd_vel;
      }
    }
    const V3 safe_ba =
        (p.prev_bias.accelerometer().allFinite() &&
         p.prev_bias.accelerometer().norm() <= p.config.max_acc_bias)
            ? p.prev_bias.accelerometer()
            : p.init_acc_bias;
    const V3 safe_bg =
        (p.prev_bias.gyroscope().allFinite() &&
         p.prev_bias.gyroscope().norm() <= p.config.max_gyro_bias)
            ? p.prev_bias.gyroscope()
            : p.init_gyro_bias;
    p.initializeGraph(stamp, fallback_pose, safe_vel, safe_ba, safe_bg);
    return BackendResult{fallback_pose, safe_vel, safe_ba, safe_bg, p.gravity_dir, true};
  }

  p.prev_state = gtsam::NavState(est_pose, est_vel);
  p.prev_bias = est_bias;
  p.prev_stamp = stamp;
  p.key = next;
  p.preintegrator->resetIntegrationAndSetBias(est_bias);

  return BackendResult{fromGtsam(est_pose),
                       est_vel,
                       est_bias.accelerometer(),
                       est_bias.gyroscope(),
                       p.gravity_dir,
                       false};
}

}  // namespace bievr
