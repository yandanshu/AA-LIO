#include "bievr_lio/tunnel/axis_estimator.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "bievr_lio/preprocess.h"
#include "bievr_lio/timing.h"
#include "bievr_lio/utils.h"
#include "nanoflann/nanoflann.hpp"

namespace bievr::tunnel {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kKinematicLengthScale = 100.0;
constexpr double kKinematicMinSpeed = 1e-3;
constexpr int kKinematicMaxIterations = 30;
const double kKinematicHuber = std::sin(5.0 * kPi / 180.0);

struct PointcloudAdaptor {
  const Pointcloud& cloud;
  inline size_t kdtree_get_point_count() const { return cloud.size(); }
  inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
    return cloud.data()(static_cast<Eigen::Index>(dim), static_cast<Eigen::Index>(idx));
  }
  template <class BBOX>
  bool kdtree_get_bbox(BBOX&) const {
    return false;
  }
};

using KdTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, PointcloudAdaptor>, PointcloudAdaptor, 3, size_t>;

Transform slopeFitTransform(const GradePlane& plane, const Transform& T_W_fit) {
  const V3 normal = plane.forward.cross(plane.lateral).normalized();
  V3 forward = T_W_fit.linear().col(0);
  forward -= normal * normal.dot(forward);
  if (forward.norm() < 1e-6) {
    forward = plane.forward;
    if (forward.dot(T_W_fit.linear().col(0)) < 0.0) forward = -forward;
  }
  forward.normalize();
  const V3 lateral = normal.cross(forward).normalized();

  Rotation R_W_slope;
  R_W_slope.col(0) = forward;
  R_W_slope.col(1) = lateral;
  R_W_slope.col(2) = normal;
  Transform T_W_slope(R_W_slope, T_W_fit.translation());
  return T_W_fit.inverse() * T_W_slope;
}

struct KinematicScore {
  bool valid = true;
  double cost = 0.0;
  Eigen::Matrix2d information = Eigen::Matrix2d::Zero();
  Eigen::Vector2d gradient = Eigen::Vector2d::Zero();
};

KinematicScore scoreKinematic(const std::vector<OrientedPoint>& points,
                              const KinematicField& field) {
  KinematicScore out;
  for (const auto& p : points) {
    const Eigen::Vector2d v = field.velocity(p.position);
    const double speed = v.norm();
    if (!std::isfinite(speed) || speed < kKinematicMinSpeed) {
      out.valid = false;
      out.cost = std::numeric_limits<double>::infinity();
      return out;
    }
    const Eigen::Vector2d r = (p.position - field.origin).head<2>() / field.length_scale;
    Eigen::Matrix2d D;
    D.col(0) = Eigen::Vector2d(-std::sin(field.psi), std::cos(field.psi));
    D.col(1) = Eigen::Vector2d(-r.y(), r.x());
    const Eigen::Vector2d n = p.normal.head<2>();
    const double numerator = n.dot(v);
    const double val = numerator / speed;
    const Eigen::Vector2d jac =
        D.transpose() * n / speed - numerator * D.transpose() * v / std::pow(speed, 3);
    if (!std::isfinite(val) || !jac.allFinite()) {
      out.valid = false;
      out.cost = std::numeric_limits<double>::infinity();
      return out;
    }
    const double a = std::abs(val);
    const double w = a > kKinematicHuber ? kKinematicHuber / a : 1.0;
    out.cost += a > kKinematicHuber ? kKinematicHuber * (a - 0.5 * kKinematicHuber) : 0.5 * a * a;
    out.information += w * jac * jac.transpose();
    out.gradient += w * val * jac;
  }
  if (!points.empty()) {
    const double inv_n = 1.0 / static_cast<double>(points.size());
    out.cost *= inv_n;
    out.information *= inv_n;
    out.gradient *= inv_n;
  }
  return out;
}

}  // namespace

Eigen::Vector2d KinematicField::velocity(const V3& p) const {
  const Eigen::Vector2d r = (p - origin).head<2>() / length_scale;
  return Eigen::Vector2d(std::cos(psi) - gamma * r.y(), std::sin(psi) + gamma * r.x());
}

V3 KinematicField::direction(const V3& p) const {
  const Eigen::Vector2d v = velocity(p);
  const double norm = v.norm();
  if (norm < 1e-12) throw std::runtime_error("Undefined kinematic field at rotation center");
  return V3(v.x() / norm, v.y() / norm, 0.0);
}

AxisEstimator::AxisEstimator(AxisEstimatorConfig config) : config_(std::move(config)) {}

std::optional<GradePlane> AxisEstimator::estimateGradePlane(
    const std::map<uint64_t, State>& states, double now_s) {
  constexpr double kWindowSeconds = 8.0;
  constexpr double kWindowMeters = 50.0;
  constexpr double kMinimumBaselineMeters = 10.0;
  constexpr double kPairMinimumMeters = 5.0;

  std::vector<V3> positions;
  positions.reserve(states.size());
  double traveled_m = 0.0;
  for (auto it = states.rbegin(); it != states.rend(); ++it) {
    if (now_s - nsToS(it->first) > kWindowSeconds) break;
    if (!it->second.p.allFinite()) continue;
    if (!positions.empty()) {
      traveled_m += (it->second.p.head<2>() - positions.back().head<2>()).norm();
      if (traveled_m > kWindowMeters) break;
    }
    positions.push_back(it->second.p);
  }
  if (positions.size() < 3 || traveled_m < kMinimumBaselineMeters) return std::nullopt;
  std::reverse(positions.begin(), positions.end());

  std::vector<double> mileage(positions.size(), 0.0);
  for (size_t i = 1; i < positions.size(); ++i) {
    mileage[i] = mileage[i - 1] + (positions[i].head<2>() - positions[i - 1].head<2>()).norm();
  }

  std::vector<double> slopes;
  slopes.reserve(positions.size() * positions.size() / 2);
  for (size_t i = 0; i < positions.size(); ++i) {
    for (size_t j = i + 1; j < positions.size(); ++j) {
      const double ds = mileage[j] - mileage[i];
      if (ds >= kPairMinimumMeters) {
        slopes.push_back((positions[j].z() - positions[i].z()) / ds);
      }
    }
  }
  if (slopes.empty()) return std::nullopt;

  const auto middle = slopes.begin() + slopes.size() / 2;
  std::nth_element(slopes.begin(), middle, slopes.end());
  const double grade = *middle;

  size_t heading_start = positions.size() - 1;
  while (heading_start > 0 && mileage.back() - mileage[heading_start] < kMinimumBaselineMeters) {
    --heading_start;
  }
  V3 horizontal = positions.back() - positions[heading_start];
  horizontal.z() = 0.0;
  if (horizontal.norm() < 3.0 || !std::isfinite(grade)) return std::nullopt;
  horizontal.normalize();

  GradePlane result;
  result.grade = grade;
  result.baseline_m = mileage.back();
  result.forward = (horizontal + grade * V3::UnitZ()).normalized();
  result.lateral = V3::UnitZ().cross(horizontal).normalized();
  return result;
}

void AxisEstimator::sampleCylindricalGrid(const Pointcloud& input, const AxisEstimatorConfig& cfg,
                                          Pointcloud& before, Pointcloud& after) {
  before.clear();
  after.clear();
  const double du = cfg.cylindrical_axial_spacing_m;
  const double da_deg = cfg.cylindrical_angular_spacing_deg;
  if (!std::isfinite(du) || du <= 0.0 || !std::isfinite(da_deg) || da_deg <= 0.0 ||
      da_deg > 360.0 || cfg.min_x_m >= cfg.max_x_m) {
    throw std::invalid_argument("Invalid cylindrical sampling configuration");
  }
  const double angular_count = 360.0 / da_deg;
  if (std::abs(angular_count - std::round(angular_count)) > 1e-8) {
    throw std::invalid_argument("cylindrical_angular_spacing_deg must divide 360 exactly");
  }

  const double first = std::floor(cfg.min_x_m / du);
  const double end = std::ceil(cfg.max_x_m / du);
  const size_t axial_bins = static_cast<size_t>(end - first);
  const size_t angular_bins = static_cast<size_t>(std::round(angular_count));
  const size_t cells = axial_bins * angular_bins;
  const size_t missing = std::numeric_limits<size_t>::max();
  const double da = 2.0 * kPi / static_cast<double>(angular_bins);
  const double min_r2 = cfg.min_range_m * cfg.min_range_m;

  std::vector<size_t> best(cells, missing);
  std::vector<double> best_score(cells, std::numeric_limits<double>::infinity());
  std::vector<size_t> filtered_indices;
  filtered_indices.reserve(input.size());

  for (size_t k = 0; k < input.size(); ++k) {
    const Point p = input[k];
    const double x = p.x(), y = p.y(), z = p.z();
    if (!p.allFinite() || x < cfg.min_x_m || x >= cfg.max_x_m ||
        x * x + y * y + z * z < min_r2) {
      continue;
    }
    filtered_indices.push_back(k);

    const double rel_z = z - cfg.axis_height_m;
    if (y == 0.0 && rel_z == 0.0) continue;
    double angle = std::atan2(rel_z, y);
    if (angle < 0.0) angle += 2.0 * kPi;
    if (angle >= 2.0 * kPi) angle = 0.0;

    const double bin = std::floor(x / du);
    const size_t i = static_cast<size_t>(bin - first);
    const size_t j = std::min(angular_bins - 1, static_cast<size_t>(angle / da));
    const size_t cell = i * angular_bins + j;
    const double lo = std::max(cfg.min_x_m, bin * du);
    const double hi = std::min(cfg.max_x_m, (bin + 1.0) * du);
    const double dx = (x - 0.5 * (lo + hi)) / (hi - lo);
    const double dangle = (angle - (j + 0.5) * da) / da;
    const double dist = dx * dx + dangle * dangle;
    if (dist < best_score[cell]) {
      best_score[cell] = dist;
      best[cell] = k;
    }
  }

  before.resize(filtered_indices.size());
  for (size_t idx = 0; idx < filtered_indices.size(); ++idx) {
    before[idx] = input[filtered_indices[idx]];
  }

  std::vector<size_t> selected;
  selected.reserve(std::min(cells, filtered_indices.size()));
  for (size_t cell = 0; cell < cells; ++cell) {
    if (best[cell] != missing) selected.push_back(best[cell]);
  }
  after.resize(selected.size());
  for (size_t idx = 0; idx < selected.size(); ++idx) {
    after[idx] = input[selected[idx]];
  }
}

std::vector<OrientedPoint> AxisEstimator::estimateOrientedPoints(const Pointcloud& queries,
                                                                 const Pointcloud& surface,
                                                                 const AxisEstimatorConfig& cfg) {
  std::vector<OrientedPoint> out;
  if (queries.empty() || surface.empty()) return out;

  // For very dense scans (e.g. solid-state M1 with >20k points inside [-40, 40]m), lightly
  // downsample the KD-tree surface cloud to 0.15m to speed up PCA radius search by 3x while
  // keeping 30-80 points per 0.6m sphere; sparse multi-beam scans pass through untouched.
  Pointcloud surface_down;
  const Pointcloud* kd_surface = &surface;
  if (surface.size() > 20000) {
    voxelDownsample(surface, surface_down, 0.15);
    if (surface_down.size() >= static_cast<size_t>(cfg.normal_min_neighbors)) {
      kd_surface = &surface_down;
    }
  }

  PointcloudAdaptor adaptor{*kd_surface};
  KdTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(16));
  tree.buildIndex();

  const double radius_sq = cfg.normal_radius_m * cfg.normal_radius_m;
  const size_t min_neighbors = static_cast<size_t>(cfg.normal_min_neighbors);
  const nanoflann::SearchParams search_params(32, 0.0f, false);

  std::vector<OrientedPoint> candidates(queries.size());
  std::vector<uint8_t> valid_mask(queries.size(), 0);

  tbb::parallel_for(tbb::blocked_range<size_t>(0, queries.size(), 64),
                    [&](const tbb::blocked_range<size_t>& range) {
                      std::vector<std::pair<size_t, double>> matches;
                      matches.reserve(128);
                      Eigen::SelfAdjointEigenSolver<M3> eigen;
                      for (size_t q_idx = range.begin(); q_idx != range.end(); ++q_idx) {
                        const Point q = queries[q_idx];
                        const double q_pt[3] = {q.x(), q.y(), q.z()};
                        matches.clear();
                        tree.radiusSearch(q_pt, radius_sq, matches, search_params);
                        if (matches.size() < min_neighbors) continue;

                        V3 mean = V3::Zero();
                        for (const auto& m : matches) mean += (*kd_surface)[m.first];
                        mean /= static_cast<double>(matches.size());

                        M3 cov = M3::Zero();
                        for (const auto& m : matches) {
                          const V3 d = (*kd_surface)[m.first] - mean;
                          cov.noalias() += d * d.transpose();
                        }
                        eigen.compute(cov / static_cast<double>(matches.size()));
                        if (eigen.info() != Eigen::Success) continue;

                        const V3 lambda = eigen.eigenvalues();
                        if (lambda[1] < 1e-4 || lambda[1] < 0.02 * lambda[2] ||
                            lambda[0] > 0.2 * lambda[1]) {
                          continue;
                        }
                        const V3 normal = eigen.eigenvectors().col(0);
                        if (normal.head<2>().norm() < cfg.normal_min_horizontal) continue;

                        auto& pt = candidates[q_idx];
                        pt.position = q;
                        pt.normal = normal;
                        pt.eigenvalues = lambda;
                        pt.neighbors = static_cast<int>(matches.size());
                        valid_mask[q_idx] = 1;
                      }
                    });

  // Deterministic compaction preserving query order.
  out.reserve(queries.size());
  for (size_t i = 0; i < queries.size(); ++i) {
    if (valid_mask[i]) out.push_back(candidates[i]);
  }
  return out;
}

bool AxisEstimator::fitKinematicField(const std::vector<OrientedPoint>& points, const V3& origin,
                                      KinematicField& field, size_t& iterations,
                                      std::string& status, double length_scale) {
  iterations = 0;
  if (points.size() < 20) {
    status = "insufficient oriented points";
    return false;
  }

  const double scale =
      (std::isfinite(length_scale) && length_scale > 1e-6) ? length_scale : kKinematicLengthScale;

  M3 M = M3::Zero();
  M3 N = M3::Zero();
  for (const auto& p : points) {
    const Eigen::Vector2d r = (p.position - origin).head<2>() / scale;
    Eigen::Matrix<double, 2, 3> B;
    B << 1.0, 0.0, -r.y(), 0.0, 1.0, r.x();
    const V3 a = B.transpose() * p.normal.head<2>();
    M.noalias() += a * a.transpose();
    N.noalias() += B.transpose() * B;
  }
  const double inv_n = 1.0 / static_cast<double>(points.size());
  M *= inv_n;
  N *= inv_n;

  Eigen::SelfAdjointEigenSolver<M3> ns(N);
  if (ns.info() != Eigen::Success || ns.eigenvalues()[0] < 1e-10 * ns.eigenvalues()[2]) {
    status = "singular field normalization";
    return false;
  }
  Eigen::GeneralizedSelfAdjointEigenSolver<M3> eigen(M, N);
  if (eigen.info() != Eigen::Success) {
    status = "generalized eigensolver failed";
    return false;
  }
  const V3 evals = eigen.eigenvalues();
  if (evals[1] - evals[0] < 1e-8 * std::max(1.0, evals[2])) {
    status = "ambiguous sweep";
    return false;
  }

  V3 m = eigen.eigenvectors().col(0);
  const double speed = m.head<2>().norm();
  if (speed < 1e-8) {
    status = "reference at field singularity";
    return false;
  }
  const Eigen::Vector2d forward_hint = Eigen::Vector2d::UnitX();
  if (m.head<2>().dot(forward_hint) < 0.0) m = -m;

  field.origin = origin;
  field.length_scale = scale;
  field.psi = std::atan2(m[1], m[0]);
  field.gamma = m[2] / speed;

  KinematicScore current = scoreKinematic(points, field);
  if (!current.valid) {
    status = "initial field singularity";
    return false;
  }

  double damping = 1e-3;
  status = "iteration limit";
  for (int iter = 1; iter <= kKinematicMaxIterations; ++iter) {
    if (current.gradient.lpNorm<Eigen::Infinity>() < 1e-10) {
      status = "gradient converged";
      break;
    }
    bool accepted = false;
    Eigen::Vector2d step = Eigen::Vector2d::Zero();
    KinematicField candidate;
    KinematicScore cand_score;
    for (int trial = 0; trial < 16; ++trial) {
      Eigen::Matrix2d H = current.information;
      H.diagonal().array() += damping * current.information.diagonal().array().max(1e-8);
      step = H.ldlt().solve(-current.gradient);
      if (!step.allFinite()) {
        damping *= 10.0;
        continue;
      }
      candidate = field;
      candidate.psi += step[0];
      candidate.gamma += step[1];
      cand_score = scoreKinematic(points, candidate);
      if (cand_score.valid && cand_score.cost < current.cost) {
        accepted = true;
        break;
      }
      damping *= 10.0;
    }
    if (!accepted) {
      status = "no decreasing LM step";
      break;
    }
    const double decrease = current.cost - cand_score.cost;
    field = candidate;
    current = cand_score;
    damping = std::max(1e-12, damping * 0.3);
    iterations = static_cast<size_t>(iter);
    if (step.lpNorm<Eigen::Infinity>() < 1e-7 && decrease < 1e-10) {
      status = "converged";
      break;
    }
  }

  if (Eigen::Vector2d(std::cos(field.psi), std::sin(field.psi)).dot(forward_hint) < 0.0) {
    field.psi += kPi;
    field.gamma = -field.gamma;
  }
  field.psi = std::atan2(std::sin(field.psi), std::cos(field.psi));
  return current.valid;
}

AxisEstimate AxisEstimator::estimate(const Pointcloud& scan_I, const Transform& T_W_I_init,
                                     double scan_end_time_s,
                                     const std::map<uint64_t, State>& trajectory_states,
                                     const Transform& T_I_L) const {
  using Clock = std::chrono::steady_clock;
  timing::Timer axis_timer("05a_tunnel_axis");
  AxisEstimate out;
  if (scan_I.empty()) {
    out.status = "empty scan";
    return out;
  }

  // 1. Transform scan to base fitting frame (LiDAR or vehicle/IMU frame).
  Pointcloud scan_fit;
  if (config_.frame == "vehicle") {
    out.T_I_fit = Transform::Identity();
    scan_fit = scan_I;
  } else {
    out.T_I_fit = T_I_L;
    scan_fit = transformPoints(T_I_L.inverse(), scan_I);
  }

  // 2. Optionally rotate into trajectory-estimated slope plane.
  if (config_.fit_on_slope_plane) {
    out.grade_plane = estimateGradePlane(trajectory_states, scan_end_time_s);
    if (out.grade_plane) {
      out.slope_fit_used = true;
      out.T_fit_axis = slopeFitTransform(*out.grade_plane, T_W_I_init * out.T_I_fit);
      scan_fit = transformPoints(out.T_fit_axis.inverse(), scan_fit);
    }
  }

  try {
    // 3. Cylindrical grid sampling (pure Eigen).
    const auto t0 = Clock::now();
    sampleCylindricalGrid(scan_fit, config_, out.sampled_before, out.sampled_after);
    out.cylindrical_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (out.sampled_before.empty() || out.sampled_after.empty()) {
      out.status = "cylindrical sampler returned no points";
      return out;
    }

    // 4. TBB-parallel nanoflann PCA normal estimation.
    const auto t1 = Clock::now();
    const auto oriented = estimateOrientedPoints(out.sampled_after, out.sampled_before, config_);
    out.normal_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
    out.oriented_points = oriented.size();

    // 5. 2-parameter kinematic field fit.
    const auto t2 = Clock::now();
    const double axial_scale = std::max(std::abs(config_.min_x_m), std::abs(config_.max_x_m));
    const bool ok = fitKinematicField(oriented, V3::Zero(), out.field, out.fit_iterations,
                                      out.status, axial_scale);
    out.fit_ms = std::chrono::duration<double, std::milli>(Clock::now() - t2).count();
    if (!ok) return out;

    out.axis_fit = out.field.direction(V3::Zero()).normalized();
    const Transform T_W_fit = T_W_I_init * out.T_I_fit * out.T_fit_axis;
    out.axis_W = (T_W_fit.linear() * out.axis_fit).normalized();
    out.valid = out.axis_fit.allFinite() && out.axis_W.allFinite() && out.axis_W.norm() > 0.99;
    if (!out.valid) out.status = "invalid fitted axis";
  } catch (const std::exception& e) {
    out.valid = false;
    out.status = e.what();
  }
  return out;
}

}  // namespace bievr::tunnel
