// Levenberg-Marquardt scan-to-map registration supporting:
//   Mode 0: COIN-BIEVR baseline (geometric height + photometric residuals)
//   Mode 1: Grouped normalization (axial/nonaxial balanced height residuals, outer-frozen support)
//   Mode 2: Grouped normalization + projected tangent-plane residual & exact bilinear Jacobian
#include "bievr_lio/ls_optimizer.h"
#include "bievr_lio/tunnel/cross_section_grid.h"

#include <Eigen/Eigenvalues>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "bievr_lio/log++.h"
#include "bievr_lio/surface_sampling.h"
#include "bievr_lio/utils.h"

namespace bievr {
namespace {

inline Eigen::Matrix<double, 3, 6> computeSe3Jacobian(const Rotation& R_C_L,
                                                      const M3& skew_point) {
  Eigen::Matrix<double, 3, 6> J;
  J.block<3, 3>(0, 0).noalias() = -R_C_L * skew_point;
  J.block<3, 3>(0, 3) = R_C_L;
  return J;
}

Eigen::Quaterniond so3Exp(const Eigen::Vector3d& omega) {
  const double theta_sq = omega.dot(omega);
  double imag_factor;
  double real_factor;
  if (theta_sq < 1e-10) {
    const double theta_quad = theta_sq * theta_sq;
    imag_factor = 0.5 - (1.0 / 48.0) * theta_sq + (1.0 / 3840.0) * theta_quad;
    real_factor = 1.0 - (1.0 / 8.0) * theta_sq + (1.0 / 384.0) * theta_quad;
  } else {
    const double theta = std::sqrt(theta_sq);
    const double half_theta = 0.5 * theta;
    imag_factor = std::sin(half_theta) / theta;
    real_factor = std::cos(half_theta);
  }
  return Eigen::Quaterniond(real_factor, imag_factor * omega.x(), imag_factor * omega.y(),
                            imag_factor * omega.z());
}

// Exact SE(3) logarithmic map in right-perturbation tangent space [rot(3), trans(3)],
// matching gtsam::Pose3::Logmap(Pose3(R, t)).
Vector6 se3Log(const Transform& T) {
  const Eigen::AngleAxisd aa(T.rotation());
  const double theta = aa.angle();
  const V3 omega = theta * aa.axis();
  const M3 W = skew(omega);
  M3 V_inv = M3::Identity() - 0.5 * W;
  if (theta < 1e-5) {
    V_inv.noalias() += (1.0 / 12.0) * (W * W);
  } else {
    const double half = 0.5 * theta;
    const double c = (1.0 - half / std::tan(half)) / (theta * theta);
    V_inv.noalias() += c * (W * W);
  }
  Vector6 xi;
  xi.head<3>() = omega;
  xi.tail<3>().noalias() = V_inv * T.translation();
  return xi;
}

// Inverse right Jacobian of SO(3): Log(Exp(phi) * Exp(d)) ~= phi + J_r^{-1}(phi) * d.
M3 so3RightJacobianInv(const V3& phi) {
  const double theta = phi.norm();
  const M3 W = skew(phi);
  double c = 1.0 / 12.0;
  if (theta >= 1e-4) {
    c = (1.0 / (theta * theta)) - (1.0 + std::cos(theta)) / (2.0 * theta * std::sin(theta));
  } else {
    c = 1.0 / 12.0 + (theta * theta) / 720.0;
  }
  return M3::Identity() + 0.5 * W + c * (W * W);
}

// Orthonormal 6x4 tangent basis P_f of the gravity-preserving 4-DoF Lie subgroup:
//   [rotation around body-frame gravity axis g_I (1 DoF), body-frame translation (3 DoF)].
// Any perturbation d = P_f * u4 leaves Roll/Pitch (the 2 tilt axes orthogonal to g_I) strictly
// invariant: (R * Exp(u4[0] * g_I))^T * g_W == g_I identically.
Eigen::Matrix<double, 6, 4> makeGravitySubgroupBasis(const V3& g_I_raw) {
  Eigen::Matrix<double, 6, 4> P_f = Eigen::Matrix<double, 6, 4>::Zero();
  const V3 g_I = (g_I_raw.allFinite() && g_I_raw.norm() > 1e-6) ? g_I_raw.normalized() : V3::UnitZ();
  P_f.block<3, 1>(0, 0) = g_I;
  P_f.block<3, 3>(3, 1) = M3::Identity();
  return P_f;
}

}  // namespace

LsqRegistration::LsqRegistration(const BIEVRMap& map, const Pointcloud& source,
                                 const RegistrationConfig& config,
                                 const std::vector<double>* intensities,
                                 TunnelGroupingContext grouping, PosePriorTerm prior)
    : config_(config),
      map_(map),
      points_j_(source),
      intensities_j_(intensities),
      grouping_(std::move(grouping)),
      prior_(std::move(prior)) {
  if (grouping_.enabled) {
    if (!grouping_.axis_world.allFinite() || grouping_.axis_world.norm() < 1e-9) {
      throw std::invalid_argument("Invalid world-frame tunnel axis for grouped registration");
    }
    grouping_.axis_world.normalize();
    if (!grouping_.axis_origin_world.allFinite() || !grouping_.axis_lateral_world.allFinite()) {
      throw std::invalid_argument("Invalid world-frame tunnel curve frame for grouped registration");
    }
    grouping_.axis_lateral_world -=
        grouping_.axis_world.dot(grouping_.axis_lateral_world) * grouping_.axis_world;
    if (grouping_.axis_lateral_world.norm() < 1e-9) {
      throw std::invalid_argument("Invalid lateral direction for grouped registration");
    }
    grouping_.axis_lateral_world.normalize();
    if (!std::isfinite(grouping_.curvature)) grouping_.curvature = 0.0;
  }
  if (prior_.enabled) {
    if (!prior_.pose.matrix().allFinite() || !prior_.information.allFinite() ||
        !prior_.gravity_dir_world.allFinite() || prior_.gravity_dir_world.norm() < 1e-6 ||
        !(prior_.frame_sigma_m > 0.0)) {
      prior_.enabled = false;
    } else {
      prior_.gravity_dir_world.normalize();
      prior_.information = 0.5 * (prior_.information + prior_.information.transpose());
    }
  }
}

Transform LsqRegistration::computeTransformation(const Transform& T_W_I_init) {
  Transform x0 = T_W_I_init;

  skew_points_j_.resize(points_j_.size());
  tbb::parallel_for(tbb::blocked_range<size_t>(0, points_j_.size()),
                    [&](const tbb::blocked_range<size_t>& r) {
                      for (size_t i = r.begin(); i != r.end(); ++i) {
                        skew_points_j_[i] = skew(points_j_[i]);
                      }
                    });

  for (int i = 0; i < config_.max_iterations && !converged_; ++i) {
    Transform delta;
    if (!stepLm(x0, delta)) {
      LOG(W, "LsqRegistration: LM did not converge.");
      break;
    }
    converged_ = isConverged(delta);
  }

  // Under tight coupling, re-linearize once at the final accepted pose x0 so (last_lidar_H_,
  // last_lidar_b_) is exact at x0 for the 6D GTSAM HessianFactor commit.
  if (prior_.enabled) {
    Matrix66 H_final;
    Vector6 b_final;
    linearize(x0, &H_final, &b_final);
  }

  // Record translational degeneracy eigenvalue from the unweighted physical information matrix
  // (immune to grouped axial reweighting so backend degeneracy detection is never blinded).
  if (num_effective_points_ > 0 && last_H_tt_raw_.allFinite()) {
    const M3 H_tt = 0.5 * (last_H_tt_raw_ + last_H_tt_raw_.transpose());
    Eigen::SelfAdjointEigenSolver<M3> eig(H_tt);
    min_translation_eigenvalue_ =
        (eig.info() == Eigen::Success && eig.eigenvalues().allFinite()) ? eig.eigenvalues()[0] : 0.0;
  } else {
    min_translation_eigenvalue_ = 0.0;
  }

  return x0;
}

bool LsqRegistration::isConverged(const Transform& delta) const {
  const Eigen::Matrix3d R = delta.linear() - Eigen::Matrix3d::Identity();
  const Eigen::Vector3d t = delta.translation();
  const double r_max = (R.array().abs() / config_.rotation_epsilon).maxCoeff();
  const double t_max = (t.array().abs() / config_.transformation_epsilon).maxCoeff();
  return std::max(r_max, t_max) < 1.0;
}

double LsqRegistration::linearize(const Transform& T_W_I, Matrix66* H, Vector6* b) {
  double cost =
      useTunnelFormulation() ? linearizeTunnel(T_W_I, H, b) : linearizeBaseline(T_W_I, H, b);
  if (H && b) {
    if (prior_.enabled && prior_.gravity_preserving) {
      // Restrict the committed BIEVR quadratic factor strictly to the gravity-preserving 4-DoF
      // subgroup (Yaw around g_I + 3D translation), exerting exactly zero Roll/Pitch torque on
      // ISAM2 while preserving full ground-plane z stiffness on forward-looking LiDARs.
      const V3 g_I = T_W_I.rotation().transpose() * prior_.gravity_dir_world;
      const Eigen::Matrix<double, 6, 4> P_f = makeGravitySubgroupBasis(g_I);
      const Eigen::Matrix4d H4_L = P_f.transpose() * (*H) * P_f;
      const Eigen::Vector4d b4_L = P_f.transpose() * (*b);
      Matrix66 H_commit = P_f * H4_L * P_f.transpose();
      last_lidar_H_ = 0.5 * (H_commit + H_commit.transpose());
      last_lidar_b_ = P_f * b4_L;
    } else {
      last_lidar_H_ = 0.5 * ((*H) + (*H).transpose());
      last_lidar_b_ = *b;
    }
  }
  if (prior_.enabled) {
    const Vector6 e_prior = se3Log(prior_.pose.inverse() * T_W_I);
    const Vector6 Lambda_e = prior_.information * e_prior;
    cost += 0.5 * e_prior.dot(Lambda_e);
    if (H && b) {
      Matrix66 J_p = Matrix66::Identity();
      J_p.topLeftCorner<3, 3>() = so3RightJacobianInv(e_prior.head<3>());
      *H += J_p.transpose() * prior_.information * J_p;
      *b += J_p.transpose() * Lambda_e;
    }
  }
  if (H && b) {
    last_H_ = *H;
  }
  return cost;
}

double LsqRegistration::linearizeBaseline(const Transform& T_W_I, Matrix66* H, Vector6* b) {
  const bool compute_jacobians = (H != nullptr && b != nullptr);
  const bool tight = prior_.enabled;
  Accumulator identity;
  identity.huber_delta = config_.huber_delta;
  const double inv_size = map_.inv_px_size;

  // Freeze per-point orthogonal plane normalization 1/|n| at outer iteration so inner LM steps
  // evaluate the exact same smooth 1/N-normalized metric objective.
  if (tight && compute_jacobians) {
    frozen_base_inv_n_.assign(points_j_.size(), 1.0);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, points_j_.size(), 256),
                      [&](const tbb::blocked_range<size_t>& range) {
                        for (size_t i = range.begin(); i != range.end(); ++i) {
                          const Point p_W = T_W_I.linear() * points_j_[i] + T_W_I.translation();
                          const Voxel* voxel = lookupVoxel(map_, p_W);
                          if (!voxel) continue;
                          const Point p_C = voxel->T_C_W_ * p_W;
                          const double x = p_C.x() * inv_size;
                          const double y = p_C.y() * inv_size;
                          double height = 0.0, dIdx = 0.0, dIdy = 0.0;
                          if (!config_.img_residual ||
                              sampleHeightCentralDiff(voxel, x, y, height, dIdx, dIdy)) {
                            const double sx = config_.img_jacobian ? dIdx * inv_size : 0.0;
                            const double sy = config_.img_jacobian ? dIdy * inv_size : 0.0;
                            const double n_norm = std::sqrt(1.0 + sx * sx + sy * sy);
                            if (n_norm > 1e-6 && std::isfinite(n_norm)) {
                              frozen_base_inv_n_[i] = 1.0 / n_norm;
                            }
                          }
                        }
                      });
  }

  // On outer iteration under tight coupling, accumulate with unit weight and apply exact 1/N
  // normalization once total valid count N is known; inner LM steps reuse frozen_base_point_weight_.
  const double eval_w = (tight && !compute_jacobians) ? frozen_base_point_weight_ : 1.0;

  Accumulator total = tbb::parallel_deterministic_reduce(
      tbb::blocked_range<size_t>(0, points_j_.size()), identity,
      [&](const tbb::blocked_range<size_t>& r, Accumulator acc) -> Accumulator {
        for (size_t i = r.begin(); i != r.end(); ++i) {
          const Point p_W = T_W_I.linear() * points_j_[i] + T_W_I.translation();
          const Voxel* voxel = lookupVoxel(map_, p_W);
          if (!voxel) continue;

          const auto& T_C_W = voxel->T_C_W_;
          const Point p_C = T_C_W * p_W;
          const double x = p_C.x() * inv_size;
          const double y = p_C.y() * inv_size;

          const double intensity_j = intensities_j_ ? (*intensities_j_)[i] : kInvalidIntensity;
          const bool photometric = intensity_j >= 0.0 && voxel->intensity_weights_.size() > 0;
          const double inv_n_i =
              (tight && i < frozen_base_inv_n_.size()) ? frozen_base_inv_n_[i] : 1.0;

          double height = 0.0;
          if (!compute_jacobians) {
            if (!config_.img_residual || sampleBilinearValue(voxel, x, y, height)) {
              acc.addGeometric((p_C.z() - height) * inv_n_i, nullptr, eval_w);
            }
            double I_photo = 0.0;
            if (photometric &&
                sampleBilinearValue(voxel->intensity_smoothed_, voxel->intensity_weights_, x, y,
                                    I_photo)) {
              acc.addPhotometric(config_.photo_scale * (intensity_j - I_photo), nullptr, eval_w);
            }
            continue;
          }

          const Rotation R_C_L = T_C_W.linear() * T_W_I.linear();
          const Eigen::Matrix<double, 3, 6> se3_jac = computeSe3Jacobian(R_C_L, skew_points_j_[i]);

          double dIdx = 0.0, dIdy = 0.0;
          if (!config_.img_residual || sampleHeightCentralDiff(voxel, x, y, height, dIdx, dIdy)) {
            Eigen::Matrix<double, 1, 2> I_jac = Eigen::Matrix<double, 1, 2>::Zero();
            if (config_.img_jacobian) {
              I_jac << dIdx * inv_size, dIdy * inv_size;
            }
            const Row6 J = (se3_jac.row(2) - I_jac * se3_jac.topRows<2>()) * inv_n_i;
            acc.addGeometric((p_C.z() - height) * inv_n_i, &J, 1.0);
          }

          double I_photo = 0.0, ix = 0.0, iy = 0.0;
          if (photometric &&
              sampleBilinearCentralDiff(voxel->intensity_smoothed_, voxel->intensity_weights_, x, y,
                                        I_photo, ix, iy)) {
            Eigen::Matrix<double, 1, 2> I_jac;
            I_jac << ix * config_.photo_scale * inv_size, iy * config_.photo_scale * inv_size;
            const Row6 J = -(I_jac * se3_jac.topRows<2>());
            acc.addPhotometric(config_.photo_scale * (intensity_j - I_photo), &J, 1.0);
          }
        }
        return acc;
      },
      [](const Accumulator& a, const Accumulator& b_acc) -> Accumulator {
        Accumulator out = a;
        out.merge(b_acc);
        return out;
      });

  if (compute_jacobians) {
    if (tight) {
      const int n_obs = std::max(1, total.count + total.photo_count);
      frozen_base_point_weight_ =
          1.0 / (static_cast<double>(n_obs) * prior_.frame_sigma_m * prior_.frame_sigma_m);
      total.H *= frozen_base_point_weight_;
      total.b *= frozen_base_point_weight_;
      total.error_sum *= frozen_base_point_weight_;
    } else {
      frozen_base_point_weight_ = 1.0;
    }
    *H = total.H;
    *b = total.b;
    last_H_tt_raw_ = total.H_tt_raw;
    num_effective_points_ = total.count;
    num_photometric_points_ = total.photo_count;
    num_axial_points_ = 0;
    num_nonaxial_points_ = 0;
  }
  return total.error_sum;
}

double LsqRegistration::linearizeTunnel(const Transform& T_W_I, Matrix66* H, Vector6* b) {
  const bool compute_jacobians = (H != nullptr && b != nullptr);
  const bool projected_mode = (config_.optimization_mode == 2);
  const double inv_size = map_.inv_px_size;

  // Outer iteration: freeze voxel correspondences, tangent planes, axial classes, group weights,
  // and local affine photometric models so inner LM trial steps evaluate a smooth, fixed objective.
  if (compute_jacobians) {
    candidates_.resize(points_j_.size());
    const V3 axis_W = grouping_.axis_world;
    tunnel::SectionBasis axis_frame;
    axis_frame.origin_W = grouping_.axis_origin_world;
    axis_frame.axis_W = axis_W;
    axis_frame.lateral_W = grouping_.axis_lateral_world;
    axis_frame.curvature = grouping_.curvature;
    const double axial_cos = std::cos(grouping_.axial_angle_threshold_deg * M_PI / 180.0);

    tbb::parallel_for(tbb::blocked_range<size_t>(0, points_j_.size(), 256),
                      [&](const tbb::blocked_range<size_t>& range) {
                        for (size_t i = range.begin(); i != range.end(); ++i) {
                          Candidate& cand = candidates_[i];
                          cand.geometric = false;
                          cand.axial = false;
                          cand.photometric = false;

                          const Point p_W = T_W_I * points_j_[i];
                          const Voxel* voxel = lookupVoxel(map_, p_W);
                          if (!voxel) continue;

                          const Point p_C = voxel->T_C_W_ * p_W;
                          const double x = p_C.x() * inv_size;
                          const double y = p_C.y() * inv_size;

                          double height = 0.0, dIdx = 0.0, dIdy = 0.0;
                          if (!config_.img_residual ||
                              sampleHeightExact(*voxel, x, y, height, dIdx, dIdy)) {
                            const double slope_x = config_.img_jacobian ? dIdx * inv_size : 0.0;
                            const double slope_y = config_.img_jacobian ? dIdy * inv_size : 0.0;
                            V3 normal_W;
                            double normal_length = 0.0;
                            if (computeSurfaceNormalWorld(*voxel, dIdx * inv_size, dIdy * inv_size,
                                                          normal_W, normal_length)) {
                              V3 local_axis_W = axis_W;
                              tunnel::localAxisDirection(p_W, axis_frame, local_axis_W);
                              const double gamma =
                                  std::clamp(normal_W.dot(local_axis_W), -1.0, 1.0);
                              const bool is_axial = isAxialAlignment(std::abs(gamma), axial_cos);
                              const double residual_scale =
                                  (projected_mode || prior_.enabled) ? (1.0 / normal_length) : 1.0;
                              const double angular_weight =
                                  projected_mode
                                      ? (is_axial ? (gamma * gamma)
                                                  : std::max(0.0, 1.0 - gamma * gamma))
                                      : 1.0;
                              if (std::isfinite(residual_scale) && residual_scale >= 1e-12 &&
                                  std::isfinite(angular_weight) && angular_weight >= 1e-12) {
                                cand.geometric = true;
                                cand.axial = is_axial;
                                cand.geo = FrozenGeoRow{i,       voxel,          p_C,
                                                        height,  slope_x,        slope_y,
                                                        residual_scale, angular_weight, 1.0};
                              }
                            }
                          }

                          const double intensity =
                              intensities_j_ ? (*intensities_j_)[i] : kInvalidIntensity;
                          if (intensity >= 0.0 && voxel->intensity_weights_.size() > 0) {
                            double val = 0.0, ix = 0.0, iy = 0.0;
                            if (sampleBilinearExact(voxel->intensity_smoothed_,
                                                    voxel->intensity_weights_, x, y, val, ix, iy)) {
                              cand.photometric = true;
                              cand.photo =
                                  FrozenPhotoRow{i, voxel, p_C, val, ix * inv_size, iy * inv_size};
                            }
                          }
                        }
                      });

    size_t n_axial = 0, n_nonaxial = 0;
    double s_axial = 0.0, s_nonaxial = 0.0;
    for (const Candidate& c : candidates_) {
      if (!c.geometric) continue;
      if (c.axial) {
        ++n_axial;
        s_axial += c.geo.angular_weight;
      } else {
        ++n_nonaxial;
        s_nonaxial += c.geo.angular_weight;
      }
    }
    const double n_total = static_cast<double>(n_axial + n_nonaxial);
    double w_axial = 1.0;
    double w_nonaxial = 1.0;
    const int min_axial = std::max(1, grouping_.min_axial_points);
    const double max_w = std::max(1.0, grouping_.max_axial_weight);
    if (static_cast<int>(n_axial) >= min_axial && n_nonaxial > 0 && s_axial > 0.0 &&
        s_nonaxial > 0.0) {
      w_axial = std::min(max_w, n_total / (2.0 * s_axial));
      w_nonaxial = std::max(0.0, (n_total - w_axial * s_axial) / s_nonaxial);
    } else {
      const double s_total = s_axial + s_nonaxial;
      const double w_uniform = (s_total > 0.0) ? (n_total / s_total) : 1.0;
      w_axial = w_uniform;
      w_nonaxial = w_uniform;
    }

    frozen_geo_rows_.clear();
    frozen_photo_rows_.clear();
    frozen_geo_rows_.reserve(n_axial + n_nonaxial);
    for (const Candidate& c : candidates_) {
      if (c.geometric) {
        FrozenGeoRow row = c.geo;
        row.group_weight = (c.axial ? w_axial : w_nonaxial) * row.angular_weight;
        frozen_geo_rows_.push_back(row);
      }
      if (c.photometric) {
        frozen_photo_rows_.push_back(c.photo);
      }
    }

    num_axial_points_ = static_cast<int>(n_axial);
    num_nonaxial_points_ = static_cast<int>(n_nonaxial);
    num_effective_points_ = static_cast<int>(n_axial + n_nonaxial);
    num_photometric_points_ = static_cast<int>(frozen_photo_rows_.size());
  }

  Accumulator identity;
  identity.huber_delta = config_.huber_delta;
  const double n_obs =
      std::max(1.0, static_cast<double>(frozen_geo_rows_.size() + frozen_photo_rows_.size()));
  const double inv_var =
      prior_.enabled ? (1.0 / (n_obs * prior_.frame_sigma_m * prior_.frame_sigma_m)) : 1.0;

  // TBB-parallel evaluation of frozen geometric rows. At the outer linearization point
  // (compute_jacobians == true), p_C == row.anchor_C identically so we skip redundant transforms.
  Accumulator geo_total = tbb::parallel_deterministic_reduce(
      tbb::blocked_range<size_t>(0, frozen_geo_rows_.size(), 256), identity,
      [&](const tbb::blocked_range<size_t>& range, Accumulator acc) -> Accumulator {
        if (compute_jacobians) {
          for (size_t k = range.begin(); k != range.end(); ++k) {
            const FrozenGeoRow& row = frozen_geo_rows_[k];
            const double residual = row.residual_scale * (row.anchor_C.z() - row.height);
            if (!std::isfinite(residual)) {
              acc.error_sum = std::numeric_limits<double>::infinity();
              return acc;
            }
            const Rotation R_C_L = row.voxel->T_C_W_.linear() * T_W_I.linear();
            const Eigen::Matrix<double, 3, 6> se3_jac =
                computeSe3Jacobian(R_C_L, skew_points_j_[row.index]);
            const Row6 J = row.residual_scale * (se3_jac.row(2) - row.slope_x * se3_jac.row(0) -
                                                 row.slope_y * se3_jac.row(1));
            acc.addGeometric(residual, &J, row.group_weight * inv_var);
          }
        } else {
          for (size_t k = range.begin(); k != range.end(); ++k) {
            const FrozenGeoRow& row = frozen_geo_rows_[k];
            const Point p_C = row.voxel->T_C_W_ * (T_W_I * points_j_[row.index]);
            const double e = p_C.z() - row.height - row.slope_x * (p_C.x() - row.anchor_C.x()) -
                             row.slope_y * (p_C.y() - row.anchor_C.y());
            const double residual = row.residual_scale * e;
            if (!std::isfinite(residual)) {
              acc.error_sum = std::numeric_limits<double>::infinity();
              return acc;
            }
            acc.addGeometric(residual, nullptr, row.group_weight * inv_var);
          }
        }
        return acc;
      },
      [](const Accumulator& a, const Accumulator& b_acc) -> Accumulator {
        Accumulator out = a;
        out.merge(b_acc);
        return out;
      });

  if (!std::isfinite(geo_total.error_sum)) return std::numeric_limits<double>::infinity();

  // Evaluation of frozen photometric rows (skip TBB launch overhead for small photometric sets).
  const auto evalPhotoRange = [&](size_t begin, size_t end, Accumulator& acc) {
    if (compute_jacobians) {
      for (size_t k = begin; k != end; ++k) {
        const FrozenPhotoRow& row = frozen_photo_rows_[k];
        const double residual = config_.photo_scale * ((*intensities_j_)[row.index] - row.value);
        if (!std::isfinite(residual)) {
          acc.error_sum = std::numeric_limits<double>::infinity();
          return;
        }
        const Rotation R_C_L = row.voxel->T_C_W_.linear() * T_W_I.linear();
        const Eigen::Matrix<double, 3, 6> se3_jac =
            computeSe3Jacobian(R_C_L, skew_points_j_[row.index]);
        Eigen::Matrix<double, 1, 2> I_jac;
        I_jac << row.slope_x * config_.photo_scale, row.slope_y * config_.photo_scale;
        const Row6 J = -(I_jac * se3_jac.topRows<2>());
        acc.addPhotometric(residual, &J, inv_var);
      }
    } else {
      for (size_t k = begin; k != end; ++k) {
        const FrozenPhotoRow& row = frozen_photo_rows_[k];
        const Point p_C = row.voxel->T_C_W_ * (T_W_I * points_j_[row.index]);
        const double image_val = row.value + row.slope_x * (p_C.x() - row.anchor_C.x()) +
                                 row.slope_y * (p_C.y() - row.anchor_C.y());
        const double residual = config_.photo_scale * ((*intensities_j_)[row.index] - image_val);
        if (!std::isfinite(residual)) {
          acc.error_sum = std::numeric_limits<double>::infinity();
          return;
        }
        acc.addPhotometric(residual, nullptr, inv_var);
      }
    }
  };

  Accumulator photo_total = identity;
  if (frozen_photo_rows_.size() < 512) {
    evalPhotoRange(0, frozen_photo_rows_.size(), photo_total);
  } else {
    photo_total = tbb::parallel_deterministic_reduce(
        tbb::blocked_range<size_t>(0, frozen_photo_rows_.size(), 256), identity,
        [&](const tbb::blocked_range<size_t>& range, Accumulator acc) -> Accumulator {
          evalPhotoRange(range.begin(), range.end(), acc);
          return acc;
        },
        [](const Accumulator& a, const Accumulator& b_acc) -> Accumulator {
          Accumulator out = a;
          out.merge(b_acc);
          return out;
        });
  }

  if (!std::isfinite(photo_total.error_sum)) return std::numeric_limits<double>::infinity();

  geo_total.merge(photo_total);
  if (compute_jacobians) {
    *H = geo_total.H;
    *b = geo_total.b;
    last_H_tt_raw_ = geo_total.H_tt_raw;
  }
  return geo_total.error_sum;
}

Matrix66 LsqRegistration::computePoseInformation(const Transform& T_W_I, double surface_sigma_m,
                                                 double bearing_sigma_deg) const {
  if (!(surface_sigma_m > 0.0) || !(bearing_sigma_deg >= 0.0) || !T_W_I.matrix().allFinite()) {
    return Matrix66::Zero();
  }
  const double surf_var = surface_sigma_m * surface_sigma_m;
  const double sin_b = std::sin(bearing_sigma_deg * M_PI / 180.0);
  const double bear_var = sin_b * sin_b;
  const double inv_size = map_.inv_px_size;
  const double delta = config_.huber_delta;
  const bool have_skew = (skew_points_j_.size() == points_j_.size());

  struct VoxelObs {
    const Voxel* voxel;
    double w;
    double graz_var;
    Row6 J;
  };
  std::vector<VoxelObs> obs;
  obs.reserve(points_j_.size());

  for (size_t i = 0; i < points_j_.size(); ++i) {
    const Point p_W = T_W_I.linear() * points_j_[i] + T_W_I.translation();
    const Voxel* voxel = lookupVoxel(map_, p_W);
    if (!voxel) continue;

    const auto& T_C_W = voxel->T_C_W_;
    const Point p_C = T_C_W * p_W;
    const double x = p_C.x() * inv_size;
    const double y = p_C.y() * inv_size;

    double height = 0.0, dIdx = 0.0, dIdy = 0.0;
    if (config_.img_residual && !sampleHeightCentralDiff(voxel, x, y, height, dIdx, dIdy)) {
      continue;
    }

    const Rotation R_C_L = T_C_W.linear() * T_W_I.linear();
    const M3 skew_p = have_skew ? skew_points_j_[i] : skew(points_j_[i]);
    const Eigen::Matrix<double, 3, 6> se3_jac = computeSe3Jacobian(R_C_L, skew_p);

    Eigen::Matrix<double, 1, 2> I_jac = Eigen::Matrix<double, 1, 2>::Zero();
    if (config_.img_jacobian) {
      I_jac << dIdx * inv_size, dIdy * inv_size;
    }
    Row6 J = se3_jac.row(2) - I_jac * se3_jac.topRows<2>();
    const double n_norm = J.tail<3>().norm();
    if (!(n_norm > 1e-6) || !J.allFinite()) continue;

    // Normalize to exact orthogonal point-to-tangent-plane distance units [m].
    const double inv_n = 1.0 / n_norm;
    J *= inv_n;
    const double r_perp = (p_C.z() - height) * inv_n;
    const double abs_r = std::abs(r_perp);
    if (!std::isfinite(abs_r)) continue;
    const double w_h = (abs_r <= delta) ? 1.0 : (delta / abs_r);

    double graz_var = 0.0;
    if (bear_var > 0.0) {
      const double r_sq = points_j_[i].squaredNorm();
      if (r_sq > 1e-6) {
        const double dot = points_j_[i].dot(J.tail<3>().transpose());
        const double cos_sq = std::clamp((dot * dot) / r_sq, 0.0, 1.0);
        graz_var = r_sq * bear_var * (1.0 - cos_sq);
      }
    }
    obs.push_back(VoxelObs{voxel, w_h, graz_var, J});
  }

  if (obs.empty()) return Matrix66::Zero();

  // Deterministic per-voxel aggregation: each observed map voxel contributes at most one
  // independent surface constraint (Sherman-Morrison correlated surface + point variance).
  std::sort(obs.begin(), obs.end(),
            [](const VoxelObs& a, const VoxelObs& b) { return a.voxel < b.voxel; });

  Matrix66 Lambda = Matrix66::Zero();
  size_t idx = 0;
  while (idx < obs.size()) {
    const Voxel* v = obs[idx].voxel;
    double W_v = 0.0;
    double graz_sum = 0.0;
    Row6 J_sum = Row6::Zero();
    while (idx < obs.size() && obs[idx].voxel == v) {
      W_v += obs[idx].w;
      graz_sum += obs[idx].w * obs[idx].graz_var;
      J_sum.noalias() += obs[idx].w * obs[idx].J;
      ++idx;
    }
    if (W_v > 1e-9) {
      const Row6 J_bar = J_sum / W_v;
      const double g_bar = graz_sum / W_v;
      const double var_v = surf_var * (1.0 + 1.0 / W_v) + g_bar;
      Lambda.noalias() += (1.0 / var_v) * (J_bar.transpose() * J_bar);
    }
  }

  return 0.5 * (Lambda + Lambda.transpose());
}

bool LsqRegistration::stepLm(Transform& x0, Transform& delta) {
  Matrix66 H;
  Vector6 b;
  const double y0 = linearize(x0, &H, &b);

  const bool tunnel_mode = useTunnelFormulation();
  if ((tunnel_mode || prior_.enabled) &&
      (num_effective_points_ + num_photometric_points_ == 0 || !std::isfinite(y0) ||
       !H.allFinite() || !b.allFinite())) {
    return false;
  }

  // Under tight coupling with gravity_preserving=true, solve strictly on the 4-DoF
  // gravity-preserving Lie subgroup (Yaw around g_I + 3D body translation) so Roll/Pitch remain on
  // the IMU gravity manifold; when gravity_preserving=false, solve the full 6-DoF tightly-coupled
  // normal equation (used for 6-DoF vs 4-DoF ablation).
  const bool subgroup_4d = prior_.enabled && prior_.gravity_preserving;
  Eigen::Matrix<double, 6, 4> P_f = Eigen::Matrix<double, 6, 4>::Zero();
  Eigen::Matrix4d H4 = Eigen::Matrix4d::Zero();
  Eigen::Vector4d b4 = Eigen::Vector4d::Zero();
  if (subgroup_4d) {
    const V3 g_I = x0.rotation().transpose() * prior_.gravity_dir_world;
    P_f = makeGravitySubgroupBasis(g_I);
    H4 = P_f.transpose() * H * P_f;
    H4 = 0.5 * (H4 + H4.transpose());
    b4 = P_f.transpose() * b;
  }

  if (lm_lambda_ < 0.0) {
    const double max_diag = subgroup_4d ? H4.diagonal().array().abs().maxCoeff()
                                        : H.diagonal().array().abs().maxCoeff();
    lm_lambda_ = config_.lm_init_lambda_factor * max_diag;
  }

  double nu = 2.0;
  for (int i = 0; i < config_.lm_max_iterations; ++i) {
    Vector6 d = Vector6::Zero();
    double predicted_reduction = 0.0;
    if (subgroup_4d) {
      Eigen::LDLT<Eigen::Matrix4d> solver(H4 + lm_lambda_ * Eigen::Matrix4d::Identity());
      const Eigen::Vector4d d4 = solver.solve(-b4);
      d = P_f * d4;
      predicted_reduction = 0.5 * d4.dot(lm_lambda_ * d4 - b4);
    } else {
      Eigen::LDLT<Matrix66> solver(H + lm_lambda_ * Matrix66::Identity());
      d = solver.solve(-b);
      predicted_reduction = ((tunnel_mode || prior_.enabled) ? 0.5 : 1.0) * d.dot(lm_lambda_ * d - b);
    }
    delta.setIdentity();
    delta.linear() = so3Exp(d.head<3>()).toRotationMatrix();
    delta.translation() = d.tail<3>();

    const Transform xi = x0 * delta;
    const double yi = linearize(xi);
    const bool strict_lm = tunnel_mode || prior_.enabled;
    const double rho =
        strict_lm ? ((predicted_reduction > 0.0 && std::isfinite(predicted_reduction) &&
                      std::isfinite(yi))
                         ? (y0 - yi) / predicted_reduction
                         : -std::numeric_limits<double>::infinity())
                  : (y0 - yi) / predicted_reduction;

    if (rho < 0.0) {
      if (isConverged(delta)) {
        return true;
      }
      lm_lambda_ *= nu;
      nu *= 2.0;
      continue;
    }

    x0 = xi;
    lm_lambda_ *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
    return true;
  }
  return false;
}

}  // namespace bievr
