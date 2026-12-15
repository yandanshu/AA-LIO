#ifndef BIEVR_LIO_TUNNEL_VISUALIZATION_H_
#define BIEVR_LIO_TUNNEL_VISUALIZATION_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "bievr_lio/bievr_map.h"
#include "bievr_lio/common.h"
#include "bievr_lio/surface_sampling.h"
#include "bievr_lio/tunnel/axis_estimator.h"
#include "bievr_lio/tunnel/cross_section_grid.h"

namespace bievr::tunnel {

inline Pointcloud makeWeakDirectionLine(const V3& origin, const V3& direction) {
  Pointcloud line;
  if (!origin.allFinite() || !direction.allFinite() || direction.norm() < 1e-9) return line;
  const V3 unit = direction.normalized();
  constexpr int kHalfSteps = 100;
  constexpr double kStepMeters = 0.1;
  line.resize(2 * kHalfSteps + 1);
  for (int step = -kHalfSteps; step <= kHalfSteps; ++step) {
    line[step + kHalfSteps] = origin + step * kStepMeters * unit;
  }
  return line;
}

inline LineSegments makeCoordinateFrameAxis(const Transform& T_W_frame, int axis_index,
                                            double length_m) {
  LineSegments axis;
  if (!T_W_frame.matrix().allFinite() || axis_index < 0 || axis_index > 2 ||
      !std::isfinite(length_m) || length_m <= 0.0) {
    return axis;
  }
  axis.color = V3::Zero();
  axis.color[axis_index] = 1.0;
  axis.width = 0.06;
  axis.points = {T_W_frame.translation(),
                 T_W_frame.translation() + length_m * T_W_frame.linear().col(axis_index)};
  return axis;
}

inline Pointcloud makeAxisCurve(const KinematicField& field, const Transform& T_W_fit,
                                double axis_height, double forward_sign,
                                double min_axial_m =
                                    std::numeric_limits<double>::quiet_NaN(),
                                double max_axial_m =
                                    std::numeric_limits<double>::quiet_NaN()) {
  Pointcloud output;
  const double curvature = field.curvature();
  const double half_range =
      (std::isfinite(field.length_scale) && field.length_scale > 1.0) ? field.length_scale : 100.0;
  const double kStart = std::isfinite(min_axial_m) ? min_axial_m : -half_range;
  const double kEnd = std::isfinite(max_axial_m) ? max_axial_m : half_range;
  constexpr double kStep = 0.15;
  const double psi = field.psi;

  const auto point_at = [&](double s) -> V3 {
    if (std::abs(curvature) < 1e-8) {
      return V3(s * std::cos(psi), s * std::sin(psi), axis_height);
    }
    const double theta = psi + curvature * s;
    return V3((std::sin(theta) - std::sin(psi)) / curvature,
              (std::cos(psi) - std::cos(theta)) / curvature, axis_height);
  };

  for (double s = kStart; s <= kEnd; s += kStep) {
    output.push_back(T_W_fit * point_at(s));
  }

  const double tip_s = forward_sign < 0.0 ? kStart : kEnd;
  const V3 tip = point_at(tip_s);
  const double heading = psi + curvature * tip_s;
  const V3 tangent = forward_sign * V3(std::cos(heading), std::sin(heading), 0.0);
  const V3 lateral(-tangent.y(), tangent.x(), 0.0);

  constexpr double kArrowLength = 2.4;
  constexpr double kArrowHalfWidth = 0.9;
  constexpr int kArrowSteps = 16;
  for (int side : {-1, 1}) {
    for (int step = 0; step <= kArrowSteps; ++step) {
      const double fraction = static_cast<double>(step) / kArrowSteps;
      output.push_back(
          T_W_fit * (tip - fraction * kArrowLength * tangent + side * fraction * kArrowHalfWidth * lateral));
    }
  }
  return output;
}

inline std::pair<double, double> axialRangeInFitFrame(const Pointcloud& points_I,
                                                       const Transform& T_W_I,
                                                       const Transform& T_W_fit) {
  double min_s = std::numeric_limits<double>::quiet_NaN();
  double max_s = std::numeric_limits<double>::quiet_NaN();
  const Transform T_fit_W = T_W_fit.inverse();
  for (size_t i = 0; i < points_I.size(); ++i) {
    const Point point_fit = T_fit_W * (T_W_I * points_I[i]);
    if (!point_fit.allFinite()) continue;
    min_s = std::isfinite(min_s) ? std::min(min_s, point_fit.x()) : point_fit.x();
    max_s = std::isfinite(max_s) ? std::max(max_s, point_fit.x()) : point_fit.x();
  }
  return {min_s, max_s};
}

inline TriangleList makeCurvedGradePlaneSurface(const KinematicField& field,
                                                const Transform& T_W_fit,
                                                double min_axial_m, double max_axial_m) {
  TriangleList surface;
  surface.color = V3(217.0 / 255.0, 242.0 / 255.0, 208.0 / 255.0);  // #D9F2D0
  surface.alpha = 0.5;
  if (!std::isfinite(min_axial_m) || !std::isfinite(max_axial_m) ||
      max_axial_m <= min_axial_m) {
    return surface;
  }

  constexpr double kLateralMarginM = 1.5;
  constexpr double kAxialStepM = 0.5;
  const double half_width = CrossSectionGrid::kHalfWidth + kLateralMarginM;
  const double curvature = field.curvature();
  const double psi = field.psi;
  const size_t steps = std::max<size_t>(
      1, static_cast<size_t>(std::ceil((max_axial_m - min_axial_m) / kAxialStepM)));
  surface.points.reserve(steps * 6);

  const auto point_at = [&](double s, double lateral) {
    double x;
    double y;
    if (std::abs(curvature) < 1e-8) {
      x = s * std::cos(psi) - lateral * std::sin(psi);
      y = s * std::sin(psi) + lateral * std::cos(psi);
    } else {
      const double theta = psi + curvature * s;
      x = (std::sin(theta) - std::sin(psi)) / curvature - lateral * std::sin(theta);
      y = (std::cos(psi) - std::cos(theta)) / curvature + lateral * std::cos(theta);
    }
    return T_W_fit * V3(x, y, 0.0);
  };

  for (size_t i = 0; i < steps; ++i) {
    const double s0 = min_axial_m +
                      (max_axial_m - min_axial_m) * static_cast<double>(i) / steps;
    const double s1 = min_axial_m +
                      (max_axial_m - min_axial_m) * static_cast<double>(i + 1) / steps;
    const Point left0 = point_at(s0, -half_width);
    const Point right0 = point_at(s0, half_width);
    const Point left1 = point_at(s1, -half_width);
    const Point right1 = point_at(s1, half_width);
    surface.points.insert(surface.points.end(),
                          {left0, left1, right1, left0, right1, right0});
  }
  return surface;
}

struct ClassifiedSurfaceClouds {
  Pointcloud nonaxial_points;
  Pointcloud axial_points;
  Pointcloud invalid_points;
  Pointcloud map_axial_points;
  Pointcloud map_nonaxial_points;
};

// Build a finite grid on the slope plane spanned by the estimated forward and lateral
// directions. The grid is centered at the current pose so it follows the active local estimate.
inline LineSegments makeGradePlaneGrid(const Point& origin, const GradePlane& plane,
                                       double half_forward_m, double half_lateral_m,
                                       double spacing_m) {
  LineSegments out;
  out.color = V3(150.0 / 255.0, 220.0 / 255.0, 248.0 / 255.0);  // #96DCF8
  out.width = 0.035;
  if (!origin.allFinite() || !plane.forward.allFinite() || !plane.lateral.allFinite() ||
      !std::isfinite(half_forward_m) || !std::isfinite(half_lateral_m) ||
      !std::isfinite(spacing_m) || half_forward_m <= 0.0 || half_lateral_m <= 0.0 ||
      spacing_m <= 0.0 || plane.forward.norm() < 1e-9 || plane.lateral.norm() < 1e-9) {
    return out;
  }

  const V3 forward = plane.forward.normalized();
  V3 lateral = plane.lateral - forward * forward.dot(plane.lateral);
  if (lateral.norm() < 1e-9) return out;
  lateral.normalize();

  const int forward_steps = static_cast<int>(std::ceil(half_forward_m / spacing_m));
  const int lateral_steps = static_cast<int>(std::ceil(half_lateral_m / spacing_m));
  out.points.reserve(static_cast<size_t>(2 * (2 * lateral_steps + 1 + 2 * forward_steps + 1)));
  for (int i = -forward_steps; i <= forward_steps; ++i) {
    const double along = std::clamp(static_cast<double>(i) * spacing_m, -half_forward_m,
                                    half_forward_m);
    out.points.push_back(origin + along * forward - half_lateral_m * lateral);
    out.points.push_back(origin + along * forward + half_lateral_m * lateral);
  }
  for (int i = -lateral_steps; i <= lateral_steps; ++i) {
    const double across = std::clamp(static_cast<double>(i) * spacing_m, -half_lateral_m,
                                     half_lateral_m);
    out.points.push_back(origin - half_forward_m * forward + across * lateral);
    out.points.push_back(origin + half_forward_m * forward + across * lateral);
  }
  return out;
}

// Classifies source points into axial/nonaxial/invalid using the shared curved-axis frame and
// unified surface_sampling primitive.
inline ClassifiedSurfaceClouds classifySurfacePoints(const BIEVRMap& map, const Pointcloud& source,
                                                     const Transform& T_W_I,
                                                     const std::optional<SectionBasis>& axis_frame,
                                                     double axial_angle_threshold_deg) {
  struct Slot {
    Point point_W = Point::Zero();
    Point map_surface_W = Point::Zero();
    bool usable = false;
    bool invalid = false;
    bool axial = false;
  };
  std::vector<Slot> slots(source.size());
  const double axial_cos = std::cos(axial_angle_threshold_deg * M_PI / 180.0);
  size_t usable_count = 0, invalid_count = 0, axial_count = 0;

  for (size_t i = 0; i < source.size(); ++i) {
    Slot& s = slots[i];
    s.point_W = T_W_I * source[i];
    if (!s.point_W.allFinite()) continue;

    const Voxel* voxel = lookupVoxel(map, s.point_W);
    if (!voxel) {
      s.invalid = true;
      ++invalid_count;
      continue;
    }

    const Point p_C = voxel->T_C_W_ * s.point_W;
    double height = 0.0, dIdx = 0.0, dIdy = 0.0;
    if (!sampleHeightExact(*voxel, p_C.x() * map.inv_px_size, p_C.y() * map.inv_px_size, height,
                           dIdx, dIdy)) {
      s.invalid = true;
      ++invalid_count;
      continue;
    }

    V3 normal_W;
    double normal_length = 0.0;
    if (!computeSurfaceNormalWorld(*voxel, dIdx * map.inv_px_size, dIdy * map.inv_px_size,
                                   normal_W, normal_length) ||
        !std::isfinite(p_C.z() - height)) {
      s.invalid = true;
      ++invalid_count;
      continue;
    }

    s.usable = true;
    V3 local_axis_W = V3::UnitX();
    if (axis_frame) {
      local_axis_W = axis_frame->axis_W;
      localAxisDirection(s.point_W, *axis_frame, local_axis_W);
    }
    s.axial = axis_frame &&
              isAxialAlignment(std::abs(normal_W.dot(local_axis_W)), axial_cos);
    if (axis_frame) {
      s.map_surface_W = voxel->T_C_W_.inverse() * Point(p_C.x(), p_C.y(), height);
    }
    ++usable_count;
    if (s.axial) ++axial_count;
  }

  ClassifiedSurfaceClouds result;
  const size_t nonaxial_count = usable_count - axial_count;
  result.axial_points.resize(axial_count);
  result.nonaxial_points.resize(nonaxial_count);
  result.invalid_points.resize(invalid_count);
  if (axis_frame) {
    result.map_axial_points.resize(axial_count);
    result.map_nonaxial_points.resize(nonaxial_count);
  }

  size_t ai = 0, ni = 0, ii = 0;
  for (const Slot& s : slots) {
    if (s.invalid) {
      result.invalid_points[ii++] = s.point_W;
      continue;
    }
    if (!s.usable) continue;
    if (s.axial) {
      result.axial_points[ai] = s.point_W;
      if (axis_frame) result.map_axial_points[ai] = s.map_surface_W;
      ++ai;
    } else {
      result.nonaxial_points[ni] = s.point_W;
      if (axis_frame) result.map_nonaxial_points[ni] = s.map_surface_W;
      ++ni;
    }
  }
  return result;
}

}  // namespace bievr::tunnel

#endif  // BIEVR_LIO_TUNNEL_VISUALIZATION_H_
