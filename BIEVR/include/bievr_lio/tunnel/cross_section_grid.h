#ifndef BIEVR_LIO_TUNNEL_CROSS_SECTION_GRID_H_
#define BIEVR_LIO_TUNNEL_CROSS_SECTION_GRID_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "bievr_lio/common.h"

namespace bievr::tunnel {

// 3-channel cross-section projection grid:
//   channel 0: occupancy (0 or 1)
//   channel 1: mean raw reflectivity scaled to [0, 1]
//   channel 2: normalized vertical coordinate in [-1, 1]
// Layout: channel-first float32 [kChannels, kHeight, kWidth] = [3, 128, 256].
struct CrossSectionGrid {
  static constexpr int kWidth = 256;
  static constexpr int kHeight = 128;
  static constexpr int kChannels = 3;
  static constexpr size_t kPixels = static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight);
  static constexpr double kResolution = 0.1;
  static constexpr double kHalfWidth = 12.8;
  static constexpr double kHalfHeight = 6.4;

  std::vector<float> values;
  std::vector<int32_t> point_cells;  // -1 for points outside grid bounds
  size_t occupied_cells = 0;
  size_t projected_points = 0;

  float at(int channel, int row, int col) const {
    return values[(static_cast<size_t>(channel) * kHeight + row) * kWidth + col];
  }
};

struct SectionBasis {
  V3 axis_W = V3::UnitX();
  V3 lateral_W = V3::UnitY();
  V3 vertical_W = V3::UnitZ();
  V3 origin_W = V3::Zero();
  // Signed horizontal curvature kappa [1/m] in the slope plane (>0 curves left, <0 curves right).
  double curvature = 0.0;
  // Optional axial projection window (signed, in axis coordinates).
  // Legacy symmetric max_axial_range_m remains as a fallback for callers.
  double min_axial_m = 0.0;
  double max_axial_m = 0.0;
  double max_axial_range_m = 0.0;
};

inline constexpr double kProjectionFrontExtensionMeters = 5.0;

inline SectionBasis makeSectionBasis(const V3& origin_W, const V3& axis_W,
                                     const V3& gravity_up_W, double curvature = 0.0,
                                     double max_axial_range_m = 0.0,
                                     double min_axial_m = 0.0, double max_axial_m = 0.0) {
  if (!origin_W.allFinite() || !axis_W.allFinite() || !gravity_up_W.allFinite() ||
      axis_W.norm() < 1e-9 || gravity_up_W.norm() < 1e-9) {
    throw std::invalid_argument("Invalid cross-section frame");
  }
  SectionBasis basis;
  basis.axis_W = axis_W.normalized();
  const V3 up = gravity_up_W.normalized();
  basis.vertical_W = up - up.dot(basis.axis_W) * basis.axis_W;
  if (basis.vertical_W.norm() < 1e-6) {
    throw std::invalid_argument("Tunnel axis is parallel to gravity");
  }
  basis.vertical_W.normalize();
  basis.lateral_W = basis.axis_W.cross(basis.vertical_W).normalized();
  basis.vertical_W = basis.lateral_W.cross(basis.axis_W).normalized();
  basis.origin_W = origin_W;
  basis.curvature = std::isfinite(curvature) ? curvature : 0.0;
  basis.max_axial_range_m =
      (std::isfinite(max_axial_range_m) && max_axial_range_m > 0.0) ? max_axial_range_m : 0.0;
  if (std::isfinite(min_axial_m) && std::isfinite(max_axial_m) &&
      max_axial_m > min_axial_m) {
    basis.min_axial_m = min_axial_m;
    basis.max_axial_m = max_axial_m;
  } else if (basis.max_axial_range_m > 0.0) {
    basis.min_axial_m = -basis.max_axial_range_m;
    basis.max_axial_m = basis.max_axial_range_m;
  }
  return basis;
}

inline void setSectionAxialBounds(SectionBasis& basis, double min_axial_m,
                                  double max_axial_m) {
  if (std::isfinite(min_axial_m) && std::isfinite(max_axial_m) &&
      max_axial_m > min_axial_m) {
    basis.min_axial_m = min_axial_m;
    basis.max_axial_m = max_axial_m;
  }
}

// Singularity-free circular-arc lateral unwrapping valid for kappa > 0, == 0, and < 0.
// `s` is forward along axis_W, `u0` is right along lateral_W, `kappa > 0` curves left (-lateral_W).
inline bool unwrapCurvedLateral(double s, double u0, double kappa, double& u_out) {
  if (std::abs(kappa) < 1e-5) {
    u_out = u0;
    return true;
  }
  const double ku = kappa * u0;
  // Point must lie on the tunnel side of the center of curvature.
  if (1.0 + ku <= 1e-6) return false;
  const double ks = kappa * s;
  const double denom = std::sqrt((1.0 + ku) * (1.0 + ku) + ks * ks) + 1.0;
  u_out = (2.0 * u0 + kappa * (u0 * u0 + s * s)) / denom;
  return std::isfinite(u_out);
}

// Return the local centerline tangent of the circular-arc model at the section
// whose normal plane contains p_W. This is the same angle used to unwrap the
// point into curved cross-section coordinates, evaluated without atan2:
// cos(theta)=(1+kappa*u0)/rho, sin(theta)=kappa*s/rho.
inline bool localAxisDirection(const Point& p_W, const SectionBasis& basis, V3& direction_W) {
  if (!p_W.allFinite() || !basis.origin_W.allFinite() || !basis.axis_W.allFinite() ||
      !basis.lateral_W.allFinite()) {
    return false;
  }
  if (std::abs(basis.curvature) < 1e-5) {
    direction_W = basis.axis_W;
    return true;
  }

  const V3 delta = p_W - basis.origin_W;
  const double s = delta.dot(basis.axis_W);
  const double u0 = delta.dot(basis.lateral_W);
  const double along = 1.0 + basis.curvature * u0;
  const double lateral = basis.curvature * s;
  const double radius = std::hypot(along, lateral);
  if (!std::isfinite(radius) || radius < 1e-12) return false;
  direction_W = (along * basis.axis_W - lateral * basis.lateral_W) / radius;
  return direction_W.allFinite();
}

inline bool sectionAxialBoundsValid(const SectionBasis& basis) {
  return std::isfinite(basis.min_axial_m) && std::isfinite(basis.max_axial_m) &&
         basis.max_axial_m > basis.min_axial_m;
}

inline double projectionFrontAxialCoordinate(const SectionBasis& basis, double end_sign,
                                             double extension_m = 0.0) {
  const double extension =
      std::isfinite(extension_m) && extension_m > 0.0 ? extension_m : 0.0;
  return end_sign < 0.0 ? basis.min_axial_m - extension
                        : basis.max_axial_m + extension;
}

inline int32_t sectionCellFromLocal(double s, double u0, double v, const SectionBasis& basis) {
  if (!(v >= -CrossSectionGrid::kHalfHeight && v < CrossSectionGrid::kHalfHeight)) {
    return -1;
  }
  if (sectionAxialBoundsValid(basis) && (s < basis.min_axial_m || s > basis.max_axial_m)) {
    return -1;
  }
  double u = u0;
  if (!unwrapCurvedLateral(s, u0, basis.curvature, u)) return -1;
  if (!(u >= -CrossSectionGrid::kHalfWidth && u < CrossSectionGrid::kHalfWidth)) {
    return -1;
  }
  const int col = static_cast<int>(
      std::floor((u + CrossSectionGrid::kHalfWidth) / CrossSectionGrid::kResolution));
  const int row = CrossSectionGrid::kHeight - 1 -
                  static_cast<int>(std::floor((v + CrossSectionGrid::kHalfHeight) /
                                              CrossSectionGrid::kResolution));
  if (row < 0 || row >= CrossSectionGrid::kHeight || col < 0 || col >= CrossSectionGrid::kWidth) {
    return -1;
  }
  return row * CrossSectionGrid::kWidth + col;
}

inline int32_t sectionCell(const Point& p_W, const SectionBasis& basis) {
  if (!p_W.allFinite()) return -1;
  const V3 delta = p_W - basis.origin_W;
  const double s = delta.dot(basis.axis_W);
  const double u0 = delta.dot(basis.lateral_W);
  const double v = delta.dot(basis.vertical_W);
  return sectionCellFromLocal(s, u0, v, basis);
}

// Return the centerline frame at axial coordinate s. The lateral and vertical
// vectors span the normal section plane, so points can be projected onto an
// end section without changing their section coordinates.
inline bool sectionFrameAt(const SectionBasis& basis, double s, Point& center_W,
                           V3& tangent_W, V3& lateral_W) {
  const double k = basis.curvature;
  if (std::abs(k) < 1e-5) {
    center_W = basis.origin_W + s * basis.axis_W;
    tangent_W = basis.axis_W;
    lateral_W = basis.lateral_W;
    return center_W.allFinite();
  }
  const double theta = k * s;
  const double sin_theta = std::sin(theta);
  const double cos_theta = std::cos(theta);
  center_W = basis.origin_W + (sin_theta / k) * basis.axis_W +
             ((cos_theta - 1.0) / k) * basis.lateral_W;
  tangent_W = cos_theta * basis.axis_W - sin_theta * basis.lateral_W;
  lateral_W = sin_theta * basis.axis_W + cos_theta * basis.lateral_W;
  return center_W.allFinite() && tangent_W.allFinite() && lateral_W.allFinite();
}

// Project one world point to an axial end section while preserving the same curved
// cross-section coordinates used by sectionCell(). `end_sign=-1` selects the
// historical front (-axial) end; `end_sign=+1` selects the opposite end. The
// axis and lateral bases are not negated, so this changes only the axial end and
// does not mirror the section left-to-right.
inline bool projectPointToFrontSection(const Point& p_W, const SectionBasis& basis,
                                       Point& projected_W, double end_sign = -1.0,
                                       double front_extension_m = 0.0) {
  if (!p_W.allFinite() || !sectionAxialBoundsValid(basis)) return false;
  const V3 delta = p_W - basis.origin_W;
  const double s = delta.dot(basis.axis_W);
  const double u0 = delta.dot(basis.lateral_W);
  const double v = delta.dot(basis.vertical_W);
  double u = u0;
  if (sectionCellFromLocal(s, u0, v, basis) < 0 ||
      !unwrapCurvedLateral(s, u0, basis.curvature, u)) {
    return false;
  }

  Point center_W;
  V3 tangent_W;
  V3 lateral_W;
  const double signed_end =
      projectionFrontAxialCoordinate(basis, end_sign, front_extension_m);
  if (!sectionFrameAt(basis, signed_end, center_W, tangent_W, lateral_W)) {
    return false;
  }
  projected_W = center_W + u * lateral_W + v * basis.vertical_W;
  return projected_W.allFinite();
}

inline Pointcloud projectPointsToFrontSection(const Pointcloud& points_I,
                                             const std::vector<size_t>& indices,
                                             const Transform& T_W_I,
                                             const SectionBasis& basis,
                                             double end_sign = -1.0,
                                             double front_extension_m = 0.0) {
  Pointcloud projected;
  projected.data().resize(3, 0);
  projected.data().conservativeResize(3, indices.size());
  size_t count = 0;
  for (const size_t index : indices) {
    if (index >= points_I.size()) continue;
    Point p_W;
    if (!projectPointToFrontSection(T_W_I * points_I[index], basis, p_W, end_sign,
                                    front_extension_m)) {
      continue;
    }
    projected.data().col(static_cast<Eigen::Index>(count++)) = p_W;
  }
  projected.data().conservativeResize(3, count);
  return projected;
}

// Sample the 12 edges of the 3D projection window in world coordinates. For a
// curved axis, the frame is transported along the circular centerline so each
// end cap remains a true normal cross-section.
inline Pointcloud makeProjectionWindowWireframe(const SectionBasis& basis,
                                                double front_sign = 0.0,
                                                double front_extension_m = 0.0) {
  Pointcloud cloud;
  if (!basis.origin_W.allFinite() || !basis.axis_W.allFinite() ||
      !basis.lateral_W.allFinite() || !basis.vertical_W.allFinite() ||
      !sectionAxialBoundsValid(basis)) {
    return cloud;
  }
  double min_s = basis.min_axial_m;
  double max_s = basis.max_axial_m;
  if (std::isfinite(front_extension_m) && front_extension_m > 0.0) {
    if (front_sign < 0.0) {
      min_s -= front_extension_m;
    } else if (front_sign > 0.0) {
      max_s += front_extension_m;
    }
  }
  const double range = max_s - min_s;

  // Build a true normal cross-section frame at each axial station. In the curved
  // case, the tangent and lateral vectors rotate with the circular axis model;
  // therefore each end cap is a plane whose normal is the local axis tangent.
  const auto pointAt = [&](double s, double u, double v, Point& p_W) {
    Point center_W;
    V3 tangent_W;
    V3 lateral_W;
    if (!sectionFrameAt(basis, s, center_W, tangent_W, lateral_W)) return false;
    p_W = center_W + u * lateral_W + v * basis.vertical_W;
    return p_W.allFinite();
  };
  const auto appendEdge = [&](const auto& sample) {
    constexpr int kSamples = 1024;
    for (int i = 0; i <= kSamples; ++i) {
      Point p_W;
      if (sample(static_cast<double>(i) / kSamples, p_W)) cloud.push_back(p_W);
    }
  };

  constexpr double w = CrossSectionGrid::kHalfWidth;
  constexpr double h = CrossSectionGrid::kHalfHeight;
  // Longitudinal edges at lateral and vertical bounds.
  for (double u : {-w, w}) {
    for (double v : {-h, h}) {
      appendEdge([&](double t, Point& p) { return pointAt(min_s + range * t, u, v, p); });
    }
  }
  // Vertical and lateral edges at both axial end caps. Since pointAt() uses the
  // local section frame, these end caps are perpendicular to the local axis.
  for (double s : {min_s, max_s}) {
    for (double u : {-w, w}) {
      appendEdge([&](double t, Point& p) { return pointAt(s, u, -h + 2.0 * h * t, p); });
    }
    for (double v : {-h, h}) {
      appendEdge([&](double t, Point& p) { return pointAt(s, -w + 2.0 * w * t, v, p); });
    }
  }
  return cloud;
}

inline TriangleList makeProjectionSectionPlane(
    const SectionBasis& basis, double end_sign, double front_extension_m = 0.0) {
  TriangleList mesh;
  mesh.color = V3(1.0, 234.0 / 255.0, 167.0 / 255.0);
  mesh.alpha = 0.5;
  if (!sectionAxialBoundsValid(basis)) return mesh;

  Point center_W;
  V3 tangent_W;
  V3 lateral_W;
  const double s = projectionFrontAxialCoordinate(basis, end_sign, front_extension_m);
  if (!sectionFrameAt(basis, s, center_W, tangent_W, lateral_W)) return mesh;

  constexpr double w = CrossSectionGrid::kHalfWidth;
  constexpr double h = CrossSectionGrid::kHalfHeight;
  const Point bottom_left = center_W - w * lateral_W - h * basis.vertical_W;
  const Point bottom_right = center_W + w * lateral_W - h * basis.vertical_W;
  const Point top_right = center_W + w * lateral_W + h * basis.vertical_W;
  const Point top_left = center_W - w * lateral_W + h * basis.vertical_W;
  mesh.points = {bottom_left, bottom_right, top_right, bottom_left, top_right, top_left};
  return mesh;
}

// Combined atomic TriangleList containing both the translucent front cross-section plane
// and all 12 orange curved wireframe edges in a single RViz Marker (zero frame-lag misalignment).
inline TriangleList makeProjectionVolumeWithPlane(
    const SectionBasis& basis, double end_sign, double front_extension_m = 0.0) {
  TriangleList mesh;
  if (!basis.origin_W.allFinite() || !basis.axis_W.allFinite() ||
      !basis.lateral_W.allFinite() || !basis.vertical_W.allFinite() ||
      !sectionAxialBoundsValid(basis)) {
    return mesh;
  }

  double min_s = basis.min_axial_m;
  double max_s = basis.max_axial_m;
  if (std::isfinite(front_extension_m) && front_extension_m > 0.0) {
    if (end_sign < 0.0) min_s -= front_extension_m;
    else if (end_sign > 0.0) max_s += front_extension_m;
  }
  const double range = max_s - min_s;
  if (!(range > 0.0)) return mesh;

  const auto pushTri = [&](const V3& a, const V3& b, const V3& c, const Eigen::Vector4d& col) {
    mesh.points.push_back(a);
    mesh.points.push_back(b);
    mesh.points.push_back(c);
    mesh.vertex_colors.push_back(col);
    mesh.vertex_colors.push_back(col);
    mesh.vertex_colors.push_back(col);
  };
  const auto pushQuad = [&](const V3& a, const V3& b, const V3& c, const V3& d,
                            const Eigen::Vector4d& col) {
    pushTri(a, b, c, col);
    pushTri(a, c, d, col);
  };

  // Crossed thin ribbon segment so wireframe lines remain crisp from any viewing angle.
  const Eigen::Vector4d kEdgeColor(1.0, 0.62, 0.12, 0.95);
  constexpr double kHalfThick = 0.09;
  const auto pushEdgeSeg = [&](const V3& p0, const V3& p1, const V3& n1, const V3& n2) {
    pushQuad(p0 - kHalfThick * n1, p1 - kHalfThick * n1, p1 + kHalfThick * n1,
             p0 + kHalfThick * n1, kEdgeColor);
    pushQuad(p0 - kHalfThick * n2, p1 - kHalfThick * n2, p1 + kHalfThick * n2,
             p0 + kHalfThick * n2, kEdgeColor);
  };

  constexpr double w = CrossSectionGrid::kHalfWidth;
  constexpr double h = CrossSectionGrid::kHalfHeight;
  const V3 v_hat = basis.vertical_W;

  // 1. Translucent front cross-section plane.
  const double s_front = projectionFrontAxialCoordinate(basis, end_sign, front_extension_m);
  Point cf;
  V3 tf, lf;
  if (sectionFrameAt(basis, s_front, cf, tf, lf)) {
    const Eigen::Vector4d kPlaneColor(0.84, 0.79, 0.67, 0.50);
    const V3 bl = cf - w * lf - h * v_hat;
    const V3 br = cf + w * lf - h * v_hat;
    const V3 tr = cf + w * lf + h * v_hat;
    const V3 tl = cf - w * lf + h * v_hat;
    pushQuad(bl, br, tr, tl, kPlaneColor);
  }

  // 2. Four curved longitudinal edges.
  constexpr int kSteps = 48;
  for (double u : {-w, w}) {
    for (double v : {-h, h}) {
      Point prev_p;
      bool has_prev = false;
      for (int i = 0; i <= kSteps; ++i) {
        const double s = min_s + range * (static_cast<double>(i) / kSteps);
        Point c;
        V3 t, l;
        if (!sectionFrameAt(basis, s, c, t, l)) {
          has_prev = false;
          continue;
        }
        const Point p = c + u * l + v * v_hat;
        if (has_prev) pushEdgeSeg(prev_p, p, l, v_hat);
        prev_p = p;
        has_prev = true;
      }
    }
  }

  // 3. Two rectangular end caps (8 edges).
  for (double s : {min_s, max_s}) {
    Point c;
    V3 t, l;
    if (!sectionFrameAt(basis, s, c, t, l)) continue;
    const V3 bl = c - w * l - h * v_hat;
    const V3 br = c + w * l - h * v_hat;
    const V3 tr = c + w * l + h * v_hat;
    const V3 tl = c - w * l + h * v_hat;
    pushEdgeSeg(bl, br, t, v_hat);
    pushEdgeSeg(tl, tr, t, v_hat);
    pushEdgeSeg(bl, tl, t, l);
    pushEdgeSeg(br, tr, t, l);
  }

  return mesh;
}

inline TriangleList makeProjectionGridMesh(const CrossSectionGrid& grid,
                                           const SectionBasis& basis, double end_sign,
                                           double front_extension_m = 0.0) {
  if (grid.values.size() != CrossSectionGrid::kChannels * CrossSectionGrid::kPixels) {
    throw std::invalid_argument("Invalid cross-section grid size");
  }

  TriangleList mesh;
  mesh.color = V3(1.0, 234.0 / 255.0, 167.0 / 255.0);  // Match projection frame: #FFEAA7.
  mesh.alpha = 0.95;
  if (!sectionAxialBoundsValid(basis)) return mesh;

  size_t occupied = 0;
  for (size_t cell = 0; cell < CrossSectionGrid::kPixels; ++cell) {
    if (grid.values[cell] > 0.5f) ++occupied;
  }
  mesh.points.reserve(occupied * 6);

  Point center_W;
  V3 tangent_W;
  V3 lateral_W;
  const double s = projectionFrontAxialCoordinate(basis, end_sign, front_extension_m);
  if (!sectionFrameAt(basis, s, center_W, tangent_W, lateral_W)) return mesh;
  center_W += (end_sign < 0.0 ? -0.01 : 0.01) * tangent_W;

  for (int row = 0; row < CrossSectionGrid::kHeight; ++row) {
    const double v_top = CrossSectionGrid::kHalfHeight - row * CrossSectionGrid::kResolution;
    const double v_bottom = v_top - CrossSectionGrid::kResolution;
    for (int col = 0; col < CrossSectionGrid::kWidth; ++col) {
      const size_t cell = static_cast<size_t>(row) * CrossSectionGrid::kWidth + col;
      if (grid.values[cell] <= 0.5f) continue;

      const double u_left = -CrossSectionGrid::kHalfWidth + col * CrossSectionGrid::kResolution;
      const double u_right = u_left + CrossSectionGrid::kResolution;
      const Point bottom_left =
          center_W + u_left * lateral_W + v_bottom * basis.vertical_W;
      const Point bottom_right =
          center_W + u_right * lateral_W + v_bottom * basis.vertical_W;
      const Point top_right = center_W + u_right * lateral_W + v_top * basis.vertical_W;
      const Point top_left = center_W + u_left * lateral_W + v_top * basis.vertical_W;
      mesh.points.insert(mesh.points.end(),
                         {bottom_left, bottom_right, top_right,
                          bottom_left, top_right, top_left});
    }
  }
  return mesh;
}

inline RasterImage makeSemanticSegmentationImage(const CrossSectionGrid& grid,
                                                const RasterImage& semantic_mask,
                                                bool semantic_valid) {
  if (grid.values.size() != CrossSectionGrid::kChannels * CrossSectionGrid::kPixels) {
    throw std::invalid_argument("Invalid cross-section grid size");
  }
  if (semantic_valid &&
      semantic_mask.data.size() != CrossSectionGrid::kPixels) {
    throw std::invalid_argument("Invalid semantic mask for segmentation visualization");
  }

  RasterImage image;
  image.width = CrossSectionGrid::kWidth;
  image.height = CrossSectionGrid::kHeight;
  image.encoding = "rgb8";
  image.data.assign(3 * CrossSectionGrid::kPixels, 255);  // white background for empty cells
  // Dynamic target: vivid amber-gold (#F0A500); static tunnel wall: steel blue-gray (#5C6F82)
  constexpr uint8_t kTargetR = 240;
  constexpr uint8_t kTargetG = 165;
  constexpr uint8_t kTargetB = 0;
  constexpr uint8_t kStaticR = 92;
  constexpr uint8_t kStaticG = 111;
  constexpr uint8_t kStaticB = 130;
  for (size_t cell = 0; cell < CrossSectionGrid::kPixels; ++cell) {
    if (grid.values[cell] <= 0.5f) continue;
    const size_t pixel = 3 * cell;
    if (semantic_valid && semantic_mask.data[cell] == 255) {
      image.data[pixel] = kTargetR;
      image.data[pixel + 1] = kTargetG;
      image.data[pixel + 2] = kTargetB;
    } else {
      image.data[pixel] = kStaticR;
      image.data[pixel + 1] = kStaticG;
      image.data[pixel + 2] = kStaticB;
    }
  }
  return image;
}

inline CrossSectionGrid buildCrossSectionGrid(const Pointcloud& points_I,
                                              const std::vector<double>& raw_reflectivity,
                                              const Transform& T_W_I, const SectionBasis& basis) {
  if (raw_reflectivity.size() != points_I.size()) {
    throw std::invalid_argument("Cross-section point attributes are not aligned");
  }
  constexpr size_t pixels = CrossSectionGrid::kPixels;
  CrossSectionGrid grid;
  grid.values.assign(CrossSectionGrid::kChannels * pixels, 0.0f);
  grid.point_cells.assign(points_I.size(), -1);

  std::vector<uint32_t> point_count(pixels, 0);
  std::vector<uint32_t> intensity_count(pixels, 0);
  std::vector<double> intensity_sum(pixels, 0.0);

  for (int row = 0; row < CrossSectionGrid::kHeight; ++row) {
    const float v_norm = static_cast<float>(
        (CrossSectionGrid::kHalfHeight - (row + 0.5) * CrossSectionGrid::kResolution) /
        CrossSectionGrid::kHalfHeight);
    for (int col = 0; col < CrossSectionGrid::kWidth; ++col) {
      grid.values[2 * pixels + static_cast<size_t>(row) * CrossSectionGrid::kWidth + col] = v_norm;
    }
  }

  // Pre-transform the orthonormal section basis into IMU frame I once per scan to avoid
  // transforming every point by T_W_I inside the hot loop (offsets curved-unwrapping cost).
  const Rotation R_I_W = T_W_I.linear().transpose();
  const V3 axis_I = R_I_W * basis.axis_W;
  const V3 lateral_I = R_I_W * basis.lateral_W;
  const V3 vertical_I = R_I_W * basis.vertical_W;
  const V3 origin_I = R_I_W * (basis.origin_W - T_W_I.translation());

  for (size_t i = 0; i < points_I.size(); ++i) {
    const Point& p_I = points_I[i];
    if (!p_I.allFinite()) continue;
    const V3 d = p_I - origin_I;
    const double v = d.dot(vertical_I);
    if (!(v >= -CrossSectionGrid::kHalfHeight && v < CrossSectionGrid::kHalfHeight)) continue;
    const double s = d.dot(axis_I);
    if (sectionAxialBoundsValid(basis) && (s < basis.min_axial_m || s > basis.max_axial_m)) continue;
    const double u0 = d.dot(lateral_I);
    const int32_t cell = sectionCellFromLocal(s, u0, v, basis);
    if (cell < 0) continue;
    grid.point_cells[i] = cell;
    ++point_count[cell];
    ++grid.projected_points;
    if (std::isfinite(raw_reflectivity[i])) {
      intensity_sum[cell] += std::clamp(raw_reflectivity[i], 0.0, 255.0) / 255.0;
      ++intensity_count[cell];
    }
  }

  for (size_t cell = 0; cell < pixels; ++cell) {
    if (point_count[cell] > 0) {
      grid.values[cell] = 1.0f;
      ++grid.occupied_cells;
    }
    if (intensity_count[cell] > 0) {
      grid.values[pixels + cell] = static_cast<float>(intensity_sum[cell] / intensity_count[cell]);
    }
  }
  return grid;
}

inline uint8_t quantizeChannelValue(int channel, float raw_value) {
  double value = static_cast<double>(raw_value);
  if (channel == 2) value = 0.5 * (value + 1.0);
  return static_cast<uint8_t>(std::lround(255.0 * std::clamp(value, 0.0, 1.0)));
}

// Render the cross-section input grid on a clean white background (occupied cells shaded in
// intensity-modulated slate-blue for high contrast in publication figures).
inline RasterImage makeSemanticInputImage(const CrossSectionGrid& grid) {
  if (grid.values.size() != CrossSectionGrid::kChannels * CrossSectionGrid::kPixels) {
    throw std::invalid_argument("Invalid cross-section grid size");
  }
  RasterImage image;
  image.width = CrossSectionGrid::kWidth;
  image.height = CrossSectionGrid::kHeight;
  image.encoding = "rgb8";
  image.data.assign(3 * CrossSectionGrid::kPixels, 255);  // white background for empty cells
  for (size_t i = 0; i < CrossSectionGrid::kPixels; ++i) {
    if (grid.values[i] <= 0.5f) continue;
    const double refl = std::clamp(static_cast<double>(grid.values[CrossSectionGrid::kPixels + i]),
                                   0.0, 1.0);
    // Low reflectivity -> medium steel-blue (110, 132, 154); high -> deep navy (22, 42, 68)
    image.data[3 * i] = static_cast<uint8_t>(std::lround(110.0 - 88.0 * refl));
    image.data[3 * i + 1] = static_cast<uint8_t>(std::lround(132.0 - 90.0 * refl));
    image.data[3 * i + 2] = static_cast<uint8_t>(std::lround(154.0 - 86.0 * refl));
  }
  return image;
}

inline RasterImage makeChannelImage(const CrossSectionGrid& grid, int channel) {
  if (channel < 0 || channel >= CrossSectionGrid::kChannels) {
    throw std::invalid_argument("Invalid cross-section channel index");
  }
  RasterImage image;
  image.width = CrossSectionGrid::kWidth;
  image.height = CrossSectionGrid::kHeight;
  image.data.resize(CrossSectionGrid::kPixels);
  const size_t offset = static_cast<size_t>(channel) * CrossSectionGrid::kPixels;
  for (size_t i = 0; i < CrossSectionGrid::kPixels; ++i) {
    image.data[i] = quantizeChannelValue(channel, grid.values[offset + i]);
  }
  return image;
}

// Reproduces training's uint8 TIFF quantization ([0,255] / 255.0f) in one direct pass.
inline std::vector<float> toQuantizedModelInput(const CrossSectionGrid& grid) {
  std::vector<float> tensor(CrossSectionGrid::kChannels * CrossSectionGrid::kPixels);
  for (int c = 0; c < CrossSectionGrid::kChannels; ++c) {
    const size_t offset = static_cast<size_t>(c) * CrossSectionGrid::kPixels;
    for (size_t i = 0; i < CrossSectionGrid::kPixels; ++i) {
      tensor[offset + i] = static_cast<float>(quantizeChannelValue(c, grid.values[offset + i])) /
                           255.0f;
    }
  }
  return tensor;
}

}  // namespace bievr::tunnel

#endif  // BIEVR_LIO_TUNNEL_CROSS_SECTION_GRID_H_
