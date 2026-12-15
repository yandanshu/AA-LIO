#ifndef BIEVR_LIO_SURFACE_SAMPLING_H_
#define BIEVR_LIO_SURFACE_SAMPLING_H_

#include <algorithm>
#include <cmath>

#include "bievr_lio/bievr_map.h"
#include "bievr_lio/common.h"

namespace bievr {

// Unified voxel lookup: try direct hash first, then fall back to nearest observed voxel.
inline const Voxel* lookupVoxel(const BIEVRMap& map, const Point& p_W) {
  size_t hash = map.hashIndex(p_W);
  const Voxel* voxel = map.getVoxel(hash);
  if (!voxel) {
    if (!map.nearestVoxel(p_W, hash)) return nullptr;
    voxel = map.getVoxel(hash);
  }
  return voxel;
}

// Validity-normalized bilinear interpolation of voxel image `M` using weight mask `V`.
inline bool sampleBilinearValue(const Eigen::MatrixXf& M, const Eigen::MatrixXf& V,
                                const double x, const double y, double& value) {
  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  if (x0 < 0 || y0 < 0 || x1 >= M.cols() || y1 >= M.rows()) return false;

  const double u = x - x0;
  const double v = y - y0;
  const double u1 = 1.0 - u;
  const double v1 = 1.0 - v;

  const double w0 = u1 * v1 * (V(y0, x0) > 0.0f);
  const double w1 = u * v1 * (V(y0, x1) > 0.0f);
  const double w2 = u1 * v * (V(y1, x0) > 0.0f);
  const double w3 = u * v * (V(y1, x1) > 0.0f);
  const double wsum = w0 + w1 + w2 + w3;
  if (!(wsum > 0.0)) return false;

  value = (w0 * M(y0, x0) + w1 * M(y0, x1) + w2 * M(y1, x0) + w3 * M(y1, x1)) / wsum;
  return std::isfinite(value);
}

inline bool sampleBilinearValue(const Voxel* voxel, const double x, const double y, double& value) {
  return sampleBilinearValue(voxel->bump_smoothed_, voxel->bump_weights_, x, y, value);
}

// Exact derivative (quotient rule) of validity-normalized bilinear interpolation.
// Single source of truth used by Mode 1/2 classification, Mode 2 geometric/photometric Jacobians,
// and tunnel visualizations.
inline bool sampleBilinearExact(const Eigen::MatrixXf& M, const Eigen::MatrixXf& V,
                                const double x, const double y, double& value, double& dIdx,
                                double& dIdy) {
  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  if (x0 < 0 || y0 < 0 || x1 >= M.cols() || y1 >= M.rows()) return false;

  const double u = x - x0;
  const double v = y - y0;
  const double valid[4] = {
      static_cast<double>(V(y0, x0) > 0.0f),
      static_cast<double>(V(y0, x1) > 0.0f),
      static_cast<double>(V(y1, x0) > 0.0f),
      static_cast<double>(V(y1, x1) > 0.0f),
  };
  const double vals[4] = {M(y0, x0), M(y0, x1), M(y1, x0), M(y1, x1)};
  const double basis[4] = {(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v};
  const double bu[4] = {-(1.0 - v), 1.0 - v, -v, v};
  const double bv[4] = {-(1.0 - u), -u, 1.0 - u, u};

  double sum = 0.0;
  double num = 0.0;
  double sum_u = 0.0;
  double sum_v = 0.0;
  double num_u = 0.0;
  double num_v = 0.0;
  for (int i = 0; i < 4; ++i) {
    sum += valid[i] * basis[i];
    num += valid[i] * basis[i] * vals[i];
    sum_u += valid[i] * bu[i];
    sum_v += valid[i] * bv[i];
    num_u += valid[i] * bu[i] * vals[i];
    num_v += valid[i] * bv[i] * vals[i];
  }
  if (!(sum > 0.0)) return false;

  value = num / sum;
  // Guard against quotient-rule 1/sum gradient blow-up near an invalid corner: keep the valid
  // bilinear value and fall back to zero local slope (voxel PCA normal) when support is tiny.
  constexpr double kMinBilinearWeight = 0.25;
  if (sum >= kMinBilinearWeight) {
    dIdx = (num_u - value * sum_u) / sum;
    dIdy = (num_v - value * sum_v) / sum;
  } else {
    dIdx = 0.0;
    dIdy = 0.0;
  }
  return std::isfinite(value) && std::isfinite(dIdx) && std::isfinite(dIdy);
}

inline bool sampleHeightExact(const Voxel& voxel, const double x, const double y, double& height,
                              double& dIdx, double& dIdy) {
  return sampleBilinearExact(voxel.bump_smoothed_, voxel.bump_weights_, x, y, height, dIdx, dIdy);
}

// COIN-BIEVR baseline central-difference gradient (preserved for Mode 0 exact baseline equivalence).
inline bool sampleBilinearCentralDiff(const Eigen::MatrixXf& M, const Eigen::MatrixXf& V,
                                      const double x, const double y, double& value, double& dIdx,
                                      double& dIdy) {
  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  const int max_x = M.cols() - 1;
  const int max_y = M.rows() - 1;
  if (x0 < 0 || y0 < 0 || x1 > max_x || y1 > max_y) return false;

  const double dx = x - x0;
  const double dy = y - y0;
  const double dx1 = 1.0 - dx;
  const double dy1 = 1.0 - dy;

  const int v00 = V(y0, x0) > 0, v01 = V(y0, x1) > 0;
  const int v10 = V(y1, x0) > 0, v11 = V(y1, x1) > 0;
  {
    const double w0 = dx1 * dy1 * v00;
    const double w1 = dx * dy1 * v01;
    const double w2 = dx1 * dy * v10;
    const double w3 = dx * dy * v11;
    const double ws = w0 + w1 + w2 + w3;
    if (ws == 0.0) return false;
    value = (w0 * M(y0, x0) + w1 * M(y0, x1) + w2 * M(y1, x0) + w3 * M(y1, x1)) / ws;
  }

  dIdx = 0.0;
  dIdy = 0.0;

  if (x0 >= 1 && x1 + 1 <= max_x) {
    const int xm = x0 - 1;
    const int xp = x1 + 1;

    const int am0 = V(y0, xm) > 0, am2 = V(y1, xm) > 0;
    const double wm0 = dx1 * dy1 * am0;
    const double wm1 = dx * dy1 * v00;
    const double wm2 = dx1 * dy * am2;
    const double wm3 = dx * dy * v10;
    const double wms = wm0 + wm1 + wm2 + wm3;

    const int ap1 = V(y0, xp) > 0, ap3 = V(y1, xp) > 0;
    const double wp0 = dx1 * dy1 * v01;
    const double wp1 = dx * dy1 * ap1;
    const double wp2 = dx1 * dy * v11;
    const double wp3 = dx * dy * ap3;
    const double wps = wp0 + wp1 + wp2 + wp3;

    if (wms > 0.0 && wps > 0.0) {
      const double vm =
          (wm0 * M(y0, xm) + wm1 * M(y0, x0) + wm2 * M(y1, xm) + wm3 * M(y1, x0)) / wms;
      const double vp =
          (wp0 * M(y0, x1) + wp1 * M(y0, xp) + wp2 * M(y1, x1) + wp3 * M(y1, xp)) / wps;
      dIdx = 0.5 * (vp - vm);
    }
  }

  if (y0 >= 1 && y1 + 1 <= max_y) {
    const int ym = y0 - 1;
    const int yp = y1 + 1;

    const int am0 = V(ym, x0) > 0, am1 = V(ym, x1) > 0;
    const double wm0 = dx1 * dy1 * am0;
    const double wm1 = dx * dy1 * am1;
    const double wm2 = dx1 * dy * v00;
    const double wm3 = dx * dy * v01;
    const double wms = wm0 + wm1 + wm2 + wm3;

    const int ap2 = V(yp, x0) > 0, ap3 = V(yp, x1) > 0;
    const double wp0 = dx1 * dy1 * v10;
    const double wp1 = dx * dy1 * v11;
    const double wp2 = dx1 * dy * ap2;
    const double wp3 = dx * dy * ap3;
    const double wps = wp0 + wp1 + wp2 + wp3;

    if (wms > 0.0 && wps > 0.0) {
      const double vm =
          (wm0 * M(ym, x0) + wm1 * M(ym, x1) + wm2 * M(y0, x0) + wm3 * M(y0, x1)) / wms;
      const double vp =
          (wp0 * M(y1, x0) + wp1 * M(y1, x1) + wp2 * M(yp, x0) + wp3 * M(yp, x1)) / wps;
      dIdy = 0.5 * (vp - vm);
    }
  }

  return true;
}

inline bool sampleHeightCentralDiff(const Voxel* voxel, const double x, const double y,
                                    double& value, double& dIdx, double& dIdy) {
  return sampleBilinearCentralDiff(voxel->bump_smoothed_, voxel->bump_weights_, x, y, value, dIdx,
                                   dIdy);
}

// Compute unit surface normal in world frame and unnormalized normal length sqrt(sx^2 + sy^2 + 1)
// from height-image slopes (slope_x = dIdx * inv_px_size, slope_y = dIdy * inv_px_size).
inline bool computeSurfaceNormalWorld(const Voxel& voxel, const double slope_x,
                                      const double slope_y, V3& normal_W, double& normal_length) {
  const V3 normal_C(-slope_x, -slope_y, 1.0);
  normal_length = normal_C.norm();
  if (!std::isfinite(normal_length) || normal_length <= 1e-12) return false;
  normal_W = voxel.T_C_W_.linear().transpose() * (normal_C / normal_length);
  return normal_W.allFinite();
}

// A surface is classified as axial when the angle between its unit normal and the unit tunnel axis
// is smaller than `axial_angle_threshold_deg`, i.e. |n_W . axis_W| > cos(threshold).
inline bool isAxialAlignment(const double abs_dot, const double axial_cos_threshold) {
  return std::isfinite(abs_dot) && abs_dot > axial_cos_threshold;
}

}  // namespace bievr

#endif  // BIEVR_LIO_SURFACE_SAMPLING_H_
