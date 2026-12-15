#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "bievr_lio/bievr_map.h"
#include "bievr_lio/liorf_backend.h"
#include "bievr_lio/ls_optimizer.h"
#include "bievr_lio/preprocess.h"
#include "bievr_lio/surface_sampling.h"
#include "bievr_lio/tunnel/axis_estimator.h"
#include "bievr_lio/tunnel/cross_section_grid.h"
#include "bievr_lio/tunnel/semantic_filter.h"
#include "bievr_lio/tunnel/tunnel_classifier.h"
#include "bievr_lio/tunnel/visualization.h"

namespace {

#define EXPECT_TRUE(cond)                                                                         \
  do {                                                                                            \
    if (!(cond)) {                                                                                \
      std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << std::endl;       \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                    \
  do {                                                                                            \
    const double _va = (a), _vb = (b);                                                            \
    if (!std::isfinite(_va) || !std::isfinite(_vb) || std::abs(_va - _vb) > (tol)) {              \
      std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #a << "=" << _va          \
                << " vs " << #b << "=" << _vb << " (tol=" << (tol) << ")" << std::endl;           \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

void testSurfaceSamplingExactGradient() {
  Eigen::MatrixXf M(4, 4);
  M << 1.0f, 1.5f, 2.2f, 2.8f,
       1.3f, 2.0f, 2.7f, 3.1f,
       1.9f, 2.4f, 3.3f, 4.0f,
       2.5f, 3.1f, 3.9f, 4.5f;
  Eigen::MatrixXf V = Eigen::MatrixXf::Ones(4, 4);
  V(1, 2) = 0.0f;  // Mask one corner to verify validity-normalized quotient rule

  const double eps = 1e-6;
  for (double y : {0.35, 1.42, 2.18}) {
    for (double x : {0.27, 1.63, 2.41}) {
      double val = 0, dx = 0, dy = 0;
      EXPECT_TRUE(bievr::sampleBilinearExact(M, V, x, y, val, dx, dy));
      double val_px = 0, val_mx = 0, val_py = 0, val_my = 0;
      EXPECT_TRUE(bievr::sampleBilinearValue(M, V, x + eps, y, val_px));
      EXPECT_TRUE(bievr::sampleBilinearValue(M, V, x - eps, y, val_mx));
      EXPECT_TRUE(bievr::sampleBilinearValue(M, V, x, y + eps, val_py));
      EXPECT_TRUE(bievr::sampleBilinearValue(M, V, x, y - eps, val_my));
      EXPECT_NEAR(dx, (val_px - val_mx) / (2.0 * eps), 1e-4);
      EXPECT_NEAR(dy, (val_py - val_my) / (2.0 * eps), 1e-4);
    }
  }
  // Partial-validity corner singularity guard: approaching an invalid corner (sum < 0.25) must
  // preserve the bilinear value while safely clamping local slope to zero (no 1/sum explosion).
  double val = 0, dx = 0, dy = 0;
  EXPECT_TRUE(bievr::sampleBilinearExact(M, V, 1.999, 1.001, val, dx, dy));
  EXPECT_NEAR(dx, 0.0, 1e-12);
  EXPECT_NEAR(dy, 0.0, 1e-12);
  std::cout << "[PASS] testSurfaceSamplingExactGradient\n";
}

void testTunnelClassifierInputVisualization() {
  constexpr int kHeight = 32;
  constexpr int kWidth = 256;
  const int pixels = kHeight * kWidth;
  std::vector<float> input(2 * pixels, 0.0f);
  input[0] = 0.5f;
  input[pixels] = 1.0f;
  input[1] = 2.0f;  // Empty cell stays white background.
  input[2] = 2.0f;  // Occupied cell clamps normalized range to 1.
  input[pixels + 2] = 1.0f;

  const bievr::RasterImage image = bievr::tunnel::makeInputVisualization(input);
  EXPECT_TRUE(image.width == kWidth);
  EXPECT_TRUE(image.height == kHeight);
  EXPECT_TRUE(image.encoding == "rgb8");
  EXPECT_TRUE(image.data.size() == static_cast<size_t>(3 * pixels));
  EXPECT_TRUE(image.data[0] == 68);
  EXPECT_TRUE(image.data[1] == 136);
  EXPECT_TRUE(image.data[2] == 181);
  EXPECT_TRUE(image.data[3] == 255);
  EXPECT_TRUE(image.data[4] == 255);
  EXPECT_TRUE(image.data[5] == 255);
  EXPECT_TRUE(image.data[6] == 115);
  EXPECT_TRUE(image.data[7] == 200);
  EXPECT_TRUE(image.data[8] == 232);
  std::cout << "[PASS] testTunnelClassifierInputVisualization\n";
}

void testBievrMapLocalCube() {
  bievr::BIEVRMap::Config cfg;
  cfg.voxel_size = 1.0;
  cfg.px_size = 0.1;
  cfg.local_cube_enabled = true;
  cfg.local_cube_size_m = 100.0;
  cfg.local_cube_trigger_margin_m = 20.0;
  bievr::BIEVRMap map(cfg);

  bievr::Pointcloud cloud;
  for (int x = 0; x < 30; ++x) {
    for (int k = 0; k < 6; ++k) {
      cloud.push_back(bievr::Point(x * 10.0 + 0.1 * k, 0.2 * (k % 3), 0.0));
    }
  }
  map.integratePoints(cloud);
  const size_t before = map.size();
  EXPECT_TRUE(before >= 25);

  map.cropAround(bievr::Point(0.0, 0.0, 0.0));
  const auto stats = map.cropAround(bievr::Point(250.0, 0.0, 0.0));
  EXPECT_TRUE(stats.moved);
  EXPECT_TRUE(stats.removed_voxels > 0);
  EXPECT_TRUE(map.size() < before);
  std::cout << "[PASS] testBievrMapLocalCube\n";
}

void testLiorfBackend() {
  bievr::LiorfBackend::Config cfg;
  cfg.reset_interval = 4;
  cfg.failure_detection_enabled = true;
  cfg.max_velocity_m_s = 10.0;

  bievr::LiorfBackend backend(cfg);
  bievr::State s0{0, bievr::Quaternion::Identity(), bievr::V3::Zero(), bievr::V3::Zero()};
  backend.setInitialInertialState(1000000000ULL, s0, bievr::V3::Zero(), bievr::V3::Zero(),
                                  bievr::V3(0, 0, 1));

  // Typical well-constrained 6x6 LiDAR information matrix (rot ~ 0.005 rad, trans ~ 0.05 m).
  bievr::Matrix66 well_info = bievr::Matrix66::Zero();
  well_info.topLeftCorner<3, 3>() = 40000.0 * bievr::M3::Identity();
  well_info.bottomRightCorner<3, 3>() = 400.0 * bievr::M3::Identity();

  // First update anchors graph at frame 0.
  auto makeStationaryImu = [](uint64_t t0, uint64_t t1) {
    std::vector<bievr::ImuMeasurement> v;
    const int steps = 10;
    for (int i = 0; i <= steps; ++i) {
      const uint64_t t = t0 + (t1 - t0) * i / steps;
      v.push_back(bievr::ImuMeasurement{t, bievr::V3(0.0, 0.0, bievr::kGMagnitude),
                                        bievr::V3::Zero()});
    }
    return v;
  };

  uint64_t t = 1000000000ULL;
  const uint64_t dt = 100000000ULL;  // 0.1 s
  auto r0 = backend.update(t, makeStationaryImu(t - dt, t), bievr::Transform::Identity(),
                           well_info, s0, nullptr, 500);
  EXPECT_TRUE(backend.isGraphInitialized());
  EXPECT_NEAR(r0.velocity.norm(), 0.0, 1e-9);

  // Step 6 frames (crossing reset_interval = 4) with stationary IMU and Identity lidar pose.
  for (int k = 1; k <= 6; ++k) {
    const uint64_t next_t = t + dt;
    const std::optional<bievr::Transform> meas =
        (k == 3) ? std::nullopt : std::optional<bievr::Transform>(bievr::Transform::Identity());
    const std::optional<bievr::Matrix66> info =
        (k == 3) ? std::nullopt : std::optional<bievr::Matrix66>(well_info);
    auto rk = backend.update(next_t, makeStationaryImu(t, next_t), meas, info, s0, nullptr, 500);
    EXPECT_TRUE(!rk.reset_triggered);
    EXPECT_NEAR(rk.pose.translation().norm(), 0.0, 1e-2);
    EXPECT_NEAR(rk.velocity.norm(), 0.0, 5e-2);
    t = next_t;
  }

  // Anisotropic axial degeneracy: zero information along X, full information along Y/Z/rot.
  // Noisy X shift should be suppressed by IMU while Y/Z remain tightly constrained.
  bievr::Matrix66 axial_deg_info = well_info;
  axial_deg_info(3, 3) = 0.0;
  const bievr::Transform noisy_pose(bievr::Rotation::Identity(), bievr::V3(0.5, 0.0, 0.0));
  auto r_deg = backend.update(t + dt, makeStationaryImu(t, t + dt), noisy_pose, axial_deg_info, s0,
                              nullptr, 500);
  EXPECT_TRUE(r_deg.pose.translation().x() < 0.05);

  // Failure detection test: huge jump in lidar pose should drive velocity > max_velocity_m_s -> reset.
  const bievr::Transform crazy_pose(bievr::Rotation::Identity(), bievr::V3(50.0, 0.0, 0.0));
  auto r_fail = backend.update(t + 2 * dt, makeStationaryImu(t + dt, t + 2 * dt), crazy_pose,
                               well_info, s0, nullptr, 500);
  EXPECT_TRUE(r_fail.reset_triggered);

  // Gyro-Z bias observability test: starting from zero_initial_bias, a constant +0.003 rad/s
  // yaw gyro bias must converge rapidly under Identity lidar poses (no yaw bias deadlock).
  bievr::LiorfBackend::Config bg_cfg;
  bievr::LiorfBackend bg_backend(bg_cfg);
  bg_backend.setInitialInertialState(1000000000ULL, s0, bievr::V3::Zero(), bievr::V3::Zero(),
                                     bievr::V3(0, 0, 1));
  const double true_bg_z = 0.003;  // ~0.17 deg/s
  auto makeBiasedImu = [&](uint64_t t0, uint64_t t1) {
    std::vector<bievr::ImuMeasurement> v;
    const int steps = 10;
    for (int i = 0; i <= steps; ++i) {
      const uint64_t ts = t0 + (t1 - t0) * i / steps;
      v.push_back(bievr::ImuMeasurement{ts, bievr::V3(0.0, 0.0, bievr::kGMagnitude),
                                        bievr::V3(0.0, 0.0, true_bg_z)});
    }
    return v;
  };
  uint64_t tb = 1000000000ULL;
  bg_backend.update(tb, makeBiasedImu(tb - dt, tb), bievr::Transform::Identity(), well_info, s0,
                    nullptr, 500);
  bievr::BackendResult r_bg;
  for (int k = 1; k <= 30; ++k) {
    r_bg = bg_backend.update(tb + dt, makeBiasedImu(tb, tb + dt), bievr::Transform::Identity(),
                             well_info, s0, nullptr, 500);
    tb += dt;
  }
  EXPECT_NEAR(r_bg.gyro_bias.z(), true_bg_z, 5e-4);
  std::cout << "[PASS] testLiorfBackend (converged bg_z=" << r_bg.gyro_bias.z()
            << " vs true=" << true_bg_z << ")\n";
}

void testAxisEstimatorPureEigen() {
  // Synthesize a tunnel rotated by +7 degrees yaw around Z, radius 5m, length 60m.
  const double true_yaw = 7.0 * M_PI / 180.0;
  const double radius = 5.0;
  const bievr::Rotation R_yaw =
      Eigen::AngleAxisd(true_yaw, bievr::V3::UnitZ()).toRotationMatrix();

  bievr::Pointcloud scan;
  for (int ix = -60; ix <= 60; ++ix) {
    const double x = ix * 0.25;
    for (int ia = 0; ia < 180; ++ia) {
      const double a = ia * 2.0 * M_PI / 180.0;
      const bievr::V3 p_local(x, radius * std::cos(a), 2.0 + radius * std::sin(a));
      scan.push_back(R_yaw * p_local);
    }
  }

  bievr::tunnel::AxisEstimatorConfig cfg;
  cfg.frame = "vehicle";
  cfg.fit_on_slope_plane = false;
  cfg.cylindrical_axial_spacing_m = 1.0;
  cfg.cylindrical_angular_spacing_deg = 4.0;
  bievr::tunnel::AxisEstimator estimator(cfg);

  std::map<uint64_t, bievr::State> empty_states;
  const auto est = estimator.estimate(scan, bievr::Transform::Identity(), 0.0, empty_states,
                                      bievr::Transform::Identity());
  if (!est.valid) {
    std::cerr << "AxisEstimator status=" << est.status << " oriented=" << est.oriented_points
              << " before=" << est.sampled_before.size() << " after=" << est.sampled_after.size()
              << "\n";
  }
  EXPECT_TRUE(est.valid);
  const bievr::V3 expected_axis(std::cos(true_yaw), std::sin(true_yaw), 0.0);
  const double angle_err_deg =
      std::acos(std::clamp(std::abs(est.axis_W.dot(expected_axis)), 0.0, 1.0)) * 180.0 / M_PI;
  EXPECT_TRUE(angle_err_deg < 0.5);
  std::cout << "[PASS] testAxisEstimatorPureEigen (err=" << angle_err_deg << " deg, normal_ms="
            << est.normal_ms << ", fit_ms=" << est.fit_ms << ")\n";
}

void testCrossSectionGridAndDilation() {
  bievr::Pointcloud pts;
  pts.push_back(bievr::Point(0.0, 0.0, 0.0));
  pts.push_back(bievr::Point(10.0, 2.0, 1.0));
  std::vector<double> refl = {128.0, 255.0};
  const auto basis =
      bievr::tunnel::makeSectionBasis(bievr::V3::Zero(), bievr::V3::UnitX(), bievr::V3::UnitZ());
  const auto grid =
      bievr::tunnel::buildCrossSectionGrid(pts, refl, bievr::Transform::Identity(), basis);
  EXPECT_TRUE(grid.occupied_cells == 2);
  const auto tensor = bievr::tunnel::toQuantizedModelInput(grid);
  EXPECT_TRUE(tensor.size() == bievr::tunnel::CrossSectionGrid::kChannels *
                                   bievr::tunnel::CrossSectionGrid::kPixels);

  std::vector<uint8_t> mask(25, 0);
  mask[12] = 1;  // center of 5x5
  const auto dilated = bievr::tunnel::SemanticFilter::dilateMask(mask, 5, 5, 1);
  size_t ones = 0;
  for (uint8_t v : dilated) ones += v;
  EXPECT_TRUE(ones == 9);

  // Curved cross-section unwrapping tests: both left-curving (kappa > 0) and right-curving
  // (kappa < 0) R=100m tunnels must collapse all axial slices of walls at u = +/-4.0m back into
  // exact single columns, while axial clipping drops points beyond max_axial_range_m.
  const bievr::Transform T_W_I(
      Eigen::AngleAxisd(0.45, bievr::V3(0.1, -0.2, 1.0).normalized()).toRotationMatrix(),
      bievr::V3(12.3, -7.8, 3.2));
  const bievr::V3 axis_W = bievr::V3(0.8, 0.6, 0.04).normalized();
  const bievr::V3 origin_W = T_W_I.translation() + bievr::V3(0.1, -0.2, 0.3);
  for (double kappa : {0.01, -0.01}) {
    const auto cbasis =
        bievr::tunnel::makeSectionBasis(origin_W, axis_W, bievr::V3::UnitZ(), kappa, 40.0);
    const double R = 1.0 / std::abs(kappa);
    const double sign = kappa > 0.0 ? 1.0 : -1.0;  // +1: center at -R*lateral_W (left)
    const bievr::V3 center_W = origin_W - sign * R * cbasis.lateral_W;

    bievr::Pointcloud curved_I;
    std::vector<double> curved_refl;
    const bievr::Transform T_I_W = T_W_I.inverse();
    for (int ia = -18; ia <= 18; ++ia) {
      const double theta = ia * 0.02;  // arc length up to +/-36m (within 40m axial window)
      const bievr::V3 radial_dir =
          std::cos(theta) * (sign * cbasis.lateral_W) + std::sin(theta) * cbasis.axis_W;
      for (double offset : {-4.05, 4.05}) {
        const double radius = R + sign * offset;
        const bievr::V3 p_W = center_W + radius * radial_dir + 1.05 * cbasis.vertical_W;
        curved_I.push_back(T_I_W * p_W);
        curved_refl.push_back(200.0);
      }
    }
    // Add an out-of-window point at s = 55m that must be clipped.
    curved_I.push_back(T_I_W * (origin_W + 55.0 * cbasis.axis_W));
    curved_refl.push_back(200.0);

    const auto cgrid = bievr::tunnel::buildCrossSectionGrid(curved_I, curved_refl, T_W_I, cbasis);
    EXPECT_TRUE(cgrid.point_cells.back() == -1);  // s = 55m clipped by 40m window
    EXPECT_TRUE(cgrid.projected_points == curved_I.size() - 1);
    // All 37 axial slices at u = -4.0m and +4.0m must collapse into exactly 2 pixels!
    EXPECT_TRUE(cgrid.occupied_cells == 2);
    // Verify pre-transformed IMU-frame buildCrossSectionGrid matches world-frame sectionCell.
    for (size_t i = 0; i < curved_I.size(); ++i) {
      EXPECT_TRUE(cgrid.point_cells[i] == bievr::tunnel::sectionCell(T_W_I * curved_I[i], cbasis));
    }
  }
  std::cout << "[PASS] testCrossSectionGridAndDilation\n";
}

void testGradePlaneGrid() {
  const bievr::tunnel::GradePlane plane{0.2, 0.0,
                                        bievr::V3(1.0, 0.0, 0.2).normalized(),
                                        bievr::V3::UnitY()};
  const bievr::LineSegments grid = bievr::tunnel::makeGradePlaneGrid(
      bievr::V3(3.0, 4.0, 5.0), plane, 4.0, 2.0, 1.0);
  EXPECT_TRUE(!grid.points.empty());
  EXPECT_TRUE(grid.points.size() % 2 == 0);
  EXPECT_NEAR(grid.color.x(), 150.0 / 255.0, 1e-12);
  EXPECT_NEAR(grid.color.y(), 220.0 / 255.0, 1e-12);
  EXPECT_NEAR(grid.color.z(), 248.0 / 255.0, 1e-12);
  const bievr::V3 origin(3.0, 4.0, 5.0);
  const bievr::V3 normal = plane.forward.cross(plane.lateral).normalized();
  for (const bievr::V3& point : grid.points) {
    EXPECT_NEAR((point - origin).dot(normal), 0.0, 1e-9);
  }
  std::cout << "[PASS] testGradePlaneGrid\n";
}

void testCurvedGradePlaneSurface() {
  bievr::tunnel::KinematicField field;
  field.psi = 0.1;
  field.gamma = 0.5;
  field.length_scale = 10.0;
  const bievr::Transform T_W_fit = bievr::Transform::Identity();
  constexpr double min_s = -5.0;
  constexpr double max_s = 15.0;
  const bievr::TriangleList surface =
      bievr::tunnel::makeCurvedGradePlaneSurface(field, T_W_fit, min_s, max_s);
  EXPECT_TRUE(surface.points.size() == 40 * 6);
  EXPECT_NEAR(surface.alpha, 0.5, 1e-12);
  EXPECT_NEAR(surface.color.x(), 217.0 / 255.0, 1e-12);
  EXPECT_NEAR(surface.color.y(), 242.0 / 255.0, 1e-12);
  EXPECT_NEAR(surface.color.z(), 208.0 / 255.0, 1e-12);

  const double half_width = bievr::tunnel::CrossSectionGrid::kHalfWidth + 1.5;
  const auto centerline = [&](double s) {
    const double k = field.curvature();
    const double theta = field.psi + k * s;
    return bievr::V3((std::sin(theta) - std::sin(field.psi)) / k,
                     (std::cos(field.psi) - std::cos(theta)) / k, 0.0);
  };
  const bievr::V3 first_center = 0.5 * (surface.points[0] + surface.points[5]);
  const bievr::V3 last_right = surface.points[surface.points.size() - 4];
  const bievr::V3 last_left = surface.points[surface.points.size() - 5];
  const bievr::V3 last_center = 0.5 * (last_left + last_right);
  EXPECT_TRUE((first_center - centerline(min_s)).norm() < 1e-12);
  EXPECT_TRUE((last_center - centerline(max_s)).norm() < 1e-12);
  EXPECT_NEAR((last_right - last_left).norm(), 2.0 * half_width, 1e-10);
  EXPECT_TRUE((centerline(5.0) - 0.5 * (centerline(min_s) + centerline(max_s))).norm() > 0.1);
  std::cout << "[PASS] testCurvedGradePlaneSurface\n";
}

void testSemanticInputVisualization() {
  bievr::tunnel::CrossSectionGrid grid;
  grid.values.assign(bievr::tunnel::CrossSectionGrid::kChannels *
                        bievr::tunnel::CrossSectionGrid::kPixels,
                    0.0f);
  const size_t pixels = bievr::tunnel::CrossSectionGrid::kPixels;
  grid.values[0] = 1.0f;           // occupancy -> G
  grid.values[pixels] = 0.5f;       // reflectivity -> R
  grid.values[2 * pixels] = -1.0f;  // vertical -> B=0
  grid.values[pixels + 1] = 0.75f;  // empty pixels must still render black
  grid.values[2 * pixels + 1] = 1.0f;

  const bievr::RasterImage image = bievr::tunnel::makeSemanticInputImage(grid);
  EXPECT_TRUE(image.width == bievr::tunnel::CrossSectionGrid::kWidth);
  EXPECT_TRUE(image.height == bievr::tunnel::CrossSectionGrid::kHeight);
  EXPECT_TRUE(image.encoding == "rgb8");
  EXPECT_TRUE(image.data.size() == 3 * pixels);
  EXPECT_TRUE(image.data[0] == 66);
  EXPECT_TRUE(image.data[1] == 87);
  EXPECT_TRUE(image.data[2] == 111);
  EXPECT_TRUE(image.data[3] == 255);
  EXPECT_TRUE(image.data[4] == 255);
  EXPECT_TRUE(image.data[5] == 255);
  std::cout << "[PASS] testSemanticInputVisualization\n";
}

void testProjectionWindowEndCapsFollowAxis() {
  const bievr::V3 origin = bievr::V3::Zero();
  const bievr::V3 axis = bievr::V3::UnitX();
  const bievr::V3 up = bievr::V3::UnitZ();
  const bievr::tunnel::SectionBasis basis =
      bievr::tunnel::makeSectionBasis(origin, axis, up, 0.01, 10.0);
  const bievr::Pointcloud window = bievr::tunnel::makeProjectionWindowWireframe(basis);
  constexpr size_t kEdgePoints = 1025;
  EXPECT_TRUE(window.size() == 12 * kEdgePoints);

  for (size_t cap = 0; cap < 2; ++cap) {
    const double s = cap == 0 ? -10.0 : 10.0;
    const size_t start = 4 * kEdgePoints + cap * 4 * kEdgePoints;
    const bievr::V3 edge_v = window[start + 1] - window[start];
    const bievr::V3 edge_u = window[start + kEdgePoints] - window[start];
    const bievr::V3 cap_normal = edge_u.cross(edge_v).normalized();
    const double theta = 0.01 * s;
    const bievr::V3 tangent =
        std::cos(theta) * basis.axis_W - std::sin(theta) * basis.lateral_W;
    EXPECT_TRUE(std::abs(cap_normal.dot(tangent)) > 1.0 - 1e-12);
  }
  std::cout << "[PASS] testProjectionWindowEndCapsFollowAxis\n";
}

void testProjectionWindowFrontExtensionFollowsArrow() {
  const auto basis = bievr::tunnel::makeSectionBasis(
      bievr::V3::Zero(), bievr::V3::UnitX(), bievr::V3::UnitZ(), 0.01,
      10.0, -4.0, 8.0);
  constexpr double kExtension = 5.0;
  constexpr size_t kEdgePoints = 1025;

  const auto positive =
      bievr::tunnel::makeProjectionWindowWireframe(basis, 1.0, kExtension);
  EXPECT_TRUE(positive.size() == 12 * kEdgePoints);
  bievr::Point positive_center;
  bievr::V3 positive_tangent;
  bievr::V3 positive_lateral;
  EXPECT_TRUE(bievr::tunnel::sectionFrameAt(
      basis, 13.0, positive_center, positive_tangent, positive_lateral));
  const bievr::Point expected_positive =
      positive_center - bievr::tunnel::CrossSectionGrid::kHalfWidth * positive_lateral -
      bievr::tunnel::CrossSectionGrid::kHalfHeight * basis.vertical_W;
  EXPECT_TRUE((positive[kEdgePoints - 1] - expected_positive).norm() < 1e-9);
  const auto positive_plane = bievr::tunnel::makeProjectionSectionPlane(
      basis, 1.0, kExtension);
  const bievr::V3 positive_plane_center =
      (positive_plane.points[0] + positive_plane.points[1] + positive_plane.points[2] +
       positive_plane.points[3] + positive_plane.points[4] + positive_plane.points[5]) /
      6.0;
  EXPECT_TRUE((positive_plane_center - positive_center).norm() < 1e-9);

  const auto negative =
      bievr::tunnel::makeProjectionWindowWireframe(basis, -1.0, kExtension);
  EXPECT_TRUE(negative.size() == 12 * kEdgePoints);
  bievr::Point negative_center;
  bievr::V3 negative_tangent;
  bievr::V3 negative_lateral;
  EXPECT_TRUE(bievr::tunnel::sectionFrameAt(
      basis, -9.0, negative_center, negative_tangent, negative_lateral));
  const bievr::Point expected_negative =
      negative_center - bievr::tunnel::CrossSectionGrid::kHalfWidth * negative_lateral -
      bievr::tunnel::CrossSectionGrid::kHalfHeight * basis.vertical_W;
  EXPECT_TRUE((negative[0] - expected_negative).norm() < 1e-9);
  const auto negative_plane = bievr::tunnel::makeProjectionSectionPlane(
      basis, -1.0, kExtension);
  const bievr::V3 negative_plane_center =
      (negative_plane.points[0] + negative_plane.points[1] + negative_plane.points[2] +
       negative_plane.points[3] + negative_plane.points[4] + negative_plane.points[5]) /
      6.0;
  EXPECT_TRUE((negative_plane_center - negative_center).norm() < 1e-9);
  std::cout << "[PASS] testProjectionWindowFrontExtensionFollowsArrow\n";
}

void testAxialRangeIncludesFilteredPoints() {
  bievr::Pointcloud full_scan;
  full_scan.push_back(bievr::Point(-12.0, 0.0, 0.0));
  full_scan.push_back(bievr::Point(-2.0, 0.0, 0.0));
  full_scan.push_back(bievr::Point(3.0, 0.0, 0.0));
  full_scan.push_back(bievr::Point(15.0, 0.0, 0.0));
  bievr::Pointcloud kept_scan;
  kept_scan.push_back(full_scan[1]);
  kept_scan.push_back(full_scan[2]);

  const bievr::Transform identity = bievr::Transform::Identity();
  const auto full_range =
      bievr::tunnel::axialRangeInFitFrame(full_scan, identity, identity);
  const auto kept_range =
      bievr::tunnel::axialRangeInFitFrame(kept_scan, identity, identity);
  EXPECT_NEAR(full_range.first, -12.0, 1e-12);
  EXPECT_NEAR(full_range.second, 15.0, 1e-12);
  EXPECT_NEAR(kept_range.first, -2.0, 1e-12);
  EXPECT_NEAR(kept_range.second, 3.0, 1e-12);
  std::cout << "[PASS] testAxialRangeIncludesFilteredPoints\n";
}

void testSlopeFrameAxisVisualization() {
  bievr::Transform T_W_slope = bievr::Transform::Identity();
  T_W_slope.translation() = bievr::V3(1.0, 2.0, 3.0);
  T_W_slope.linear() =
      Eigen::AngleAxisd(M_PI / 2.0, bievr::V3::UnitZ()).toRotationMatrix();

  const auto x_axis = bievr::tunnel::makeCoordinateFrameAxis(T_W_slope, 0, 2.0);
  EXPECT_TRUE(x_axis.points.size() == 2);
  EXPECT_TRUE((x_axis.points[0] - bievr::V3(1.0, 2.0, 3.0)).norm() < 1e-12);
  EXPECT_TRUE((x_axis.points[1] - bievr::V3(1.0, 4.0, 3.0)).norm() < 1e-12);
  EXPECT_TRUE((x_axis.color - bievr::V3::UnitX()).norm() < 1e-12);

  const auto y_axis = bievr::tunnel::makeCoordinateFrameAxis(T_W_slope, 1, 2.0);
  EXPECT_TRUE((y_axis.points[1] - bievr::V3(-1.0, 2.0, 3.0)).norm() < 1e-12);
  EXPECT_TRUE((y_axis.color - bievr::V3::UnitY()).norm() < 1e-12);
  const auto z_axis = bievr::tunnel::makeCoordinateFrameAxis(T_W_slope, 2, 2.0);
  EXPECT_TRUE((z_axis.points[1] - bievr::V3(1.0, 2.0, 5.0)).norm() < 1e-12);
  EXPECT_TRUE((z_axis.color - bievr::V3::UnitZ()).norm() < 1e-12);
  EXPECT_TRUE(bievr::tunnel::makeCoordinateFrameAxis(T_W_slope, 3, 2.0).points.empty());
  std::cout << "[PASS] testSlopeFrameAxisVisualization\n";
}

void testProjectionSectionPlaneGeometry() {
  const bievr::tunnel::SectionBasis basis = bievr::tunnel::makeSectionBasis(
      bievr::V3::Zero(), bievr::V3::UnitX(), bievr::V3::UnitZ(), 0.01,
      20.0, -4.0, 8.0);
  const auto plane = bievr::tunnel::makeProjectionSectionPlane(basis, 1.0);
  EXPECT_TRUE(plane.points.size() == 6);
  EXPECT_NEAR(plane.alpha, 0.5, 1e-12);
  EXPECT_NEAR(plane.color.x(), 1.0, 1e-12);
  EXPECT_NEAR(plane.color.y(), 234.0 / 255.0, 1e-12);
  EXPECT_NEAR(plane.color.z(), 167.0 / 255.0, 1e-12);
  const bievr::V3 center =
      (plane.points[0] + plane.points[1] + plane.points[2] +
       plane.points[3] + plane.points[4] + plane.points[5]) / 6.0;
  bievr::Point expected_center;
  bievr::V3 tangent;
  bievr::V3 lateral;
  EXPECT_TRUE(bievr::tunnel::sectionFrameAt(basis, 8.0, expected_center, tangent, lateral));
  EXPECT_TRUE((center - expected_center).norm() < 1e-12);
  const bievr::V3 normal =
      (plane.points[1] - plane.points[0]).cross(plane.points[2] - plane.points[0]).normalized();
  EXPECT_TRUE(std::abs(normal.dot(tangent)) > 1.0 - 1e-12);
  std::cout << "[PASS] testProjectionSectionPlaneGeometry\n";
}

void testProjectionGridMeshAndSegmentationImage() {
  using bievr::tunnel::CrossSectionGrid;
  CrossSectionGrid grid;
  grid.values.assign(CrossSectionGrid::kChannels * CrossSectionGrid::kPixels, 0.0f);
  const size_t object_cell = 63 * CrossSectionGrid::kWidth + 127;
  const size_t background_cell = 64 * CrossSectionGrid::kWidth + 128;
  grid.values[object_cell] = 1.0f;
  grid.values[background_cell] = 1.0f;

  bievr::RasterImage mask;
  mask.width = CrossSectionGrid::kWidth;
  mask.height = CrossSectionGrid::kHeight;
  mask.data.assign(CrossSectionGrid::kPixels, 0);
  mask.data[object_cell] = 255;

  const auto basis = bievr::tunnel::makeSectionBasis(
      bievr::V3::Zero(), bievr::V3::UnitX(), bievr::V3::UnitZ(), 0.01,
      20.0, -2.0, 5.0);
  const auto positive_mesh =
      bievr::tunnel::makeProjectionGridMesh(grid, basis, 1.0);
  EXPECT_TRUE(positive_mesh.points.size() == 12);
  EXPECT_NEAR(positive_mesh.alpha, 0.95, 1e-12);
  EXPECT_NEAR(positive_mesh.color.x(), 1.0, 1e-12);
  EXPECT_NEAR(positive_mesh.color.y(), 234.0 / 255.0, 1e-12);
  EXPECT_NEAR(positive_mesh.color.z(), 167.0 / 255.0, 1e-12);
  const auto segmentation =
      bievr::tunnel::makeSemanticSegmentationImage(grid, mask, true);
  EXPECT_TRUE(segmentation.width == CrossSectionGrid::kWidth);
  EXPECT_TRUE(segmentation.height == CrossSectionGrid::kHeight);
  EXPECT_TRUE(segmentation.encoding == "rgb8");
  EXPECT_TRUE(segmentation.data.size() == 3 * CrossSectionGrid::kPixels);
  EXPECT_TRUE(segmentation.data[3 * object_cell] == 240);
  EXPECT_TRUE(segmentation.data[3 * object_cell + 1] == 165);
  EXPECT_TRUE(segmentation.data[3 * object_cell + 2] == 0);
  EXPECT_TRUE(segmentation.data[3 * background_cell] == 92);
  EXPECT_TRUE(segmentation.data[3 * background_cell + 1] == 111);
  EXPECT_TRUE(segmentation.data[3 * background_cell + 2] == 130);
  EXPECT_TRUE(segmentation.data[0] == 255);
  EXPECT_TRUE(segmentation.data[1] == 255);
  EXPECT_TRUE(segmentation.data[2] == 255);
  bievr::Point positive_center;
  bievr::V3 positive_tangent;
  bievr::V3 positive_lateral;
  EXPECT_TRUE(bievr::tunnel::sectionFrameAt(
      basis, 5.0, positive_center, positive_tangent, positive_lateral));
  for (const auto& point : positive_mesh.points) {
    EXPECT_NEAR((point - positive_center).dot(positive_tangent), 0.01, 1e-9);
  }
  const auto extended_mesh = bievr::tunnel::makeProjectionGridMesh(
      grid, basis, 1.0, bievr::tunnel::kProjectionFrontExtensionMeters);
  EXPECT_TRUE(bievr::tunnel::sectionFrameAt(
      basis, 10.0, positive_center, positive_tangent, positive_lateral));
  for (const auto& point : extended_mesh.points) {
    EXPECT_NEAR((point - positive_center).dot(positive_tangent), 0.01, 1e-9);
  }

  const auto negative_mesh =
      bievr::tunnel::makeProjectionGridMesh(grid, basis, -1.0);
  bievr::Point negative_center;
  bievr::V3 negative_tangent;
  bievr::V3 negative_lateral;
  EXPECT_TRUE(bievr::tunnel::sectionFrameAt(
      basis, -2.0, negative_center, negative_tangent, negative_lateral));
  for (const auto& point : negative_mesh.points) {
    EXPECT_NEAR((point - negative_center).dot(negative_tangent), -0.01, 1e-9);
  }

  std::cout << "[PASS] testProjectionGridMeshAndSegmentationImage\n";
}

void testFrontSectionProjection() {
  const bievr::tunnel::SectionBasis basis = bievr::tunnel::makeSectionBasis(
      bievr::V3::Zero(), bievr::V3::UnitX(), bievr::V3::UnitZ(), 0.0, 10.0);
  bievr::Pointcloud points;
  points.push_back(bievr::V3(0.0, 1.0, 2.0));
  points.push_back(bievr::V3(0.0, 30.0, 0.0));
  const bievr::Transform identity;
  const auto projected = bievr::tunnel::projectPointsToFrontSection(
      points, std::vector<size_t>{0, 1}, identity, basis);
  EXPECT_TRUE(projected.size() == 1);
  EXPECT_NEAR(projected[0].x(), -10.0, 1e-12);
  EXPECT_NEAR(projected[0].y(), 1.0, 1e-12);
  EXPECT_NEAR(projected[0].z(), 2.0, 1e-12);
  const auto projected_extended = bievr::tunnel::projectPointsToFrontSection(
      points, std::vector<size_t>{0}, identity, basis, -1.0,
      bievr::tunnel::kProjectionFrontExtensionMeters);
  EXPECT_TRUE(projected_extended.size() == 1);
  EXPECT_NEAR(projected_extended[0].x(), -15.0, 1e-12);
  EXPECT_NEAR(projected_extended[0].y(), 1.0, 1e-12);
  EXPECT_NEAR(projected_extended[0].z(), 2.0, 1e-12);
  const auto projected_positive = bievr::tunnel::projectPointsToFrontSection(
      points, std::vector<size_t>{0}, identity, basis, 1.0);
  EXPECT_TRUE(projected_positive.size() == 1);
  EXPECT_NEAR(projected_positive[0].x(), 10.0, 1e-12);
  EXPECT_NEAR(projected_positive[0].y(), 1.0, 1e-12);
  EXPECT_NEAR(projected_positive[0].z(), 2.0, 1e-12);

  const auto signed_basis = bievr::tunnel::makeSectionBasis(
      bievr::V3::Zero(), bievr::V3::UnitX(), bievr::V3::UnitZ(),
      0.0, 100.0, -3.0, 7.0);
  const auto projected_signed_negative = bievr::tunnel::projectPointsToFrontSection(
      points, std::vector<size_t>{0}, identity, signed_basis, -1.0);
  EXPECT_TRUE(projected_signed_negative.size() == 1);
  EXPECT_NEAR(projected_signed_negative[0].x(), -3.0, 1e-12);
  const auto projected_signed_positive = bievr::tunnel::projectPointsToFrontSection(
      points, std::vector<size_t>{0}, identity, signed_basis, 1.0);
  EXPECT_TRUE(projected_signed_positive.size() == 1);
  EXPECT_NEAR(projected_signed_positive[0].x(), 7.0, 1e-12);
  std::cout << "[PASS] testFrontSectionProjection\n";
}

void testLsqRegistrationModes() {
  // Build a box-tunnel map (left wall y=-3, right wall y=+3, floor z=0, plus an end wall x=6).
  bievr::BIEVRMap::Config mcfg;
  mcfg.voxel_size = 0.5;
  mcfg.px_size = 0.05;
  mcfg.smooth = true;
  mcfg.weighted = false;
  bievr::BIEVRMap map(mcfg);

  bievr::Pointcloud map_cloud;
  auto addPlane = [&](const bievr::V3& o, const bievr::V3& u, const bievr::V3& v, int nu, int nv,
                      double step) {
    for (int i = 0; i <= nu; ++i) {
      for (int j = 0; j <= nv; ++j) {
        map_cloud.push_back(o + (i * step) * u + (j * step) * v);
      }
    }
  };
  addPlane(bievr::V3(0, -3, 0), bievr::V3::UnitX(), bievr::V3::UnitZ(), 60, 30, 0.1);   // left wall
  addPlane(bievr::V3(0, 3, 0), bievr::V3::UnitX(), bievr::V3::UnitZ(), 60, 30, 0.1);    // right wall
  addPlane(bievr::V3(0, -3, 0), bievr::V3::UnitX(), bievr::V3::UnitY(), 60, 60, 0.1);   // floor
  addPlane(bievr::V3(6, -3, 0), bievr::V3::UnitY(), bievr::V3::UnitZ(), 60, 30, 0.1);   // axial end wall
  map.integratePoints(map_cloud);

  // Sparse scan sampled from the same geometry.
  bievr::Pointcloud scan;
  for (size_t i = 0; i < map_cloud.size(); i += 7) scan.push_back(map_cloud[i]);

  const bievr::Transform T_perturb(
      Eigen::AngleAxisd(0.02, bievr::V3(0.3, -0.4, 0.8).normalized()).toRotationMatrix(),
      bievr::V3(0.06, -0.05, 0.04));

  for (int mode : {0, 1, 2}) {
    bievr::RegistrationConfig rcfg;
    rcfg.optimization_mode = mode;
    rcfg.huber_delta = 0.2;
    bievr::TunnelGroupingContext grouping;
    grouping.enabled = (mode > 0);
    grouping.axis_world = bievr::V3::UnitX();
    grouping.axial_angle_threshold_deg = 60.0;

    bievr::LsqRegistration reg(map, scan, rcfg, nullptr, grouping);
    const bievr::Transform T_est = reg.computeTransformation(T_perturb);
    const double t_err = T_est.translation().norm();
    const double r_err_deg =
        Eigen::AngleAxisd(T_est.linear()).angle() * 180.0 / M_PI;
    EXPECT_TRUE(reg.numEffectivePoints() > 100);
    if (mode > 0) {
      EXPECT_TRUE(reg.numAxialPoints() > 10);
      EXPECT_TRUE(reg.numNonaxialPoints() > 50);
    }
    EXPECT_TRUE(t_err < 0.01);
    EXPECT_TRUE(r_err_deg < 0.2);
    EXPECT_TRUE(!reg.isDegenerate(10.0));
    std::cout << "[PASS] testLsqRegistrationMode" << mode << " (t_err=" << t_err
              << "m, r_err=" << r_err_deg << "deg, axial=" << reg.numAxialPoints()
              << ", nonaxial=" << reg.numNonaxialPoints() << ")\n";
  }

  // Degeneracy test 1: scan with ONLY side walls + floor (zero axial points).
  bievr::Pointcloud deg_scan;
  for (size_t i = 0; i < scan.size(); ++i) {
    if (scan[i].x() < 5.2) deg_scan.push_back(scan[i]);
  }
  bievr::RegistrationConfig rcfg;
  rcfg.optimization_mode = 2;
  bievr::TunnelGroupingContext grouping;
  grouping.enabled = true;
  grouping.axis_world = bievr::V3::UnitX();
  grouping.axial_angle_threshold_deg = 60.0;
  bievr::LsqRegistration deg_reg(map, deg_scan, rcfg, nullptr, grouping);
  deg_reg.computeTransformation(bievr::Transform::Identity());
  EXPECT_TRUE(deg_reg.isDegenerate(10.0));

  // Degeneracy test 2: scarce axial points (5 axial points vs hundreds of wall points) must NOT
  // blind backend degeneracy detection via grouped reweighting in Mode 1 or Mode 2.
  bievr::Pointcloud scarce_scan = deg_scan;
  int added_axial = 0;
  for (size_t i = 0; i < scan.size() && added_axial < 5; ++i) {
    if (scan[i].x() > 5.8) {
      scarce_scan.push_back(scan[i]);
      ++added_axial;
    }
  }
  for (int mode : {1, 2}) {
    bievr::RegistrationConfig scfg;
    scfg.optimization_mode = mode;
    bievr::TunnelGroupingContext sgrp = grouping;
    sgrp.min_axial_points = 1;  // Force grouped boosting even on 5 axial points
    sgrp.max_axial_weight = 10.0;
    bievr::LsqRegistration sreg(map, scarce_scan, scfg, nullptr, sgrp);
    sreg.computeTransformation(bievr::Transform::Identity());
    EXPECT_TRUE(sreg.isDegenerate(100.0));
    std::cout << "[PASS] testLsqRegistrationScarceAxialDegeneracy Mode" << mode
              << " (axial=" << sreg.numAxialPoints()
              << ", raw_min_eig=" << sreg.minTranslationEigenvalue() << ")\n";
  }
  std::cout << "[PASS] testLsqRegistrationDegeneracy (min_eig="
            << deg_reg.minTranslationEigenvalue() << ")\n";
}

void testLiorfBackendTightCoupling6D() {
  // Part 1: Verify multi-frame LiDAR-IMU MAP initialization on a moving/accelerating vehicle
  // with a 4-deg tilted world gravity and non-zero (ba, bg).
  {
    bievr::LiorfBackend::Config bcfg;
    bcfg.tight_coupling = true;
    bcfg.tight_init_frames = 10;
    bcfg.tight_frame_sigma_m = 0.005;
    bcfg.acc_noise = 0.08;
    bcfg.gyro_noise = 0.004;
    bcfg.acc_bias_walk = 2e-4;
    bcfg.gyro_bias_walk = 2e-5;
    bcfg.prior_acc_bias_sigma = 0.1;
    bcfg.prior_gyro_bias_sigma = 0.05;
    bcfg.prior_gyro_z_bias_sigma = 0.05;
    bievr::LiorfBackend backend(bcfg);
    EXPECT_TRUE(backend.supportsTightCoupling());

    const double tilt_rad = 4.0 * M_PI / 180.0;
    const bievr::Rotation R_tilt =
        Eigen::AngleAxisd(tilt_rad, bievr::V3::UnitY()).toRotationMatrix();
    const bievr::V3 g_true_W = R_tilt * bievr::V3(0.0, 0.0, -bievr::kGMagnitude);
    const bievr::V3 a_world(1.5, 0.2, 0.0);
    const bievr::V3 v0(1.0, 0.0, 0.0);
    const bievr::V3 true_bg(0.002, -0.001, 0.003);
    const bievr::V3 true_ba(0.0, 0.0, -0.04);

    bievr::State init_state;
    const uint64_t t0 = 1000000000ULL;
    backend.setInitialInertialState(t0, init_state, bievr::V3::Zero(), bievr::V3::Zero(),
                                    bievr::V3(0.0, 0.0, 1.0));

    bievr::BackendResult res;
    for (int k = 0; k < 10; ++k) {
      const double tk = k * 0.1;
      const uint64_t stamp = t0 + static_cast<uint64_t>(k) * 100000000ULL;
      const bievr::V3 pos = v0 * tk + 0.5 * a_world * tk * tk;
      const bievr::Transform pose(bievr::Rotation::Identity(), pos);

      std::vector<bievr::ImuMeasurement> imu_batch;
      if (k > 0) {
        const uint64_t t_prev = t0 + static_cast<uint64_t>(k - 1) * 100000000ULL;
        for (int j = 1; j <= 10; ++j) {
          bievr::ImuMeasurement m;
          m.stamp = t_prev + static_cast<uint64_t>(j) * 10000000ULL;
          // a_W = R*(acc_m - ba) + g_W => acc_m = R^T*(a_W - g_W) + ba
          m.acc = (a_world - g_true_W) + true_ba;
          m.gyro = true_bg;
          imu_batch.push_back(m);
        }
      }

      const bievr::PosePrior prior = backend.predictWithPrior(stamp, imu_batch, init_state);
      EXPECT_TRUE(!prior.valid);
      res = backend.updateWithResiduals(
          bievr::LinearizedResidualFactor{pose, bievr::Matrix66::Zero(), bievr::Vector6::Zero()},
          init_state);
    }

    EXPECT_TRUE(backend.isGraphInitialized());
    const bievr::V3 g_est = backend.gravityWorld();
    const double g_err_deg =
        std::acos(std::clamp(g_est.normalized().dot(g_true_W.normalized()), -1.0, 1.0)) *
        (180.0 / M_PI);
    const bievr::V3 v_true_last = v0 + a_world * 0.9;
    const double v_err = (res.velocity - v_true_last).norm();
    const double bg_err = (res.gyro_bias - true_bg).norm();
    EXPECT_TRUE(g_err_deg < 0.25);
    EXPECT_TRUE(v_err < 0.1);
    EXPECT_TRUE(bg_err < 1e-3);
    std::cout << "[PASS] testLiorfBackendTightMapInit (g_err=" << g_err_deg
              << " deg, v_err=" << v_err << " m/s, bg_err=" << bg_err << " rad/s)\n";
  }

  // Part 2: Pure isotropic 6D BIEVR tight coupling + 15x15 joint marginal resets (reset_interval=25).
  bievr::BIEVRMap::Config mcfg;
  mcfg.voxel_size = 0.5;
  mcfg.px_size = 0.05;
  mcfg.smooth = true;
  mcfg.weighted = false;
  bievr::BIEVRMap map(mcfg);

  bievr::Pointcloud map_cloud;
  auto addPlane = [&](const bievr::V3& o, const bievr::V3& u, const bievr::V3& v, int nu, int nv,
                      double step) {
    for (int i = 0; i <= nu; ++i) {
      for (int j = 0; j <= nv; ++j) {
        map_cloud.push_back(o + (i * step) * u + (j * step) * v);
      }
    }
  };
  addPlane(bievr::V3(0, -3, 0), bievr::V3::UnitX(), bievr::V3::UnitZ(), 60, 30, 0.1);
  addPlane(bievr::V3(0, 3, 0), bievr::V3::UnitX(), bievr::V3::UnitZ(), 60, 30, 0.1);
  addPlane(bievr::V3(0, -3, 0), bievr::V3::UnitX(), bievr::V3::UnitY(), 60, 60, 0.1);
  addPlane(bievr::V3(6, -3, 0), bievr::V3::UnitY(), bievr::V3::UnitZ(), 60, 30, 0.1);
  map.integratePoints(map_cloud);

  bievr::Pointcloud scan;
  for (size_t i = 0; i < map_cloud.size(); i += 7) scan.push_back(map_cloud[i]);

  bievr::LiorfBackend::Config bcfg;
  bcfg.tight_coupling = true;
  bcfg.tight_init_frames = 1;
  bcfg.tight_frame_sigma_m = 0.05;
  bcfg.reset_interval = 25;
  bcfg.acc_noise = 0.08;
  bcfg.gyro_noise = 0.004;
  bcfg.acc_bias_walk = 2e-4;
  bcfg.gyro_bias_walk = 2e-5;
  bcfg.prior_velocity_sigma = 10.0;
  bcfg.prior_acc_bias_sigma = 0.01;
  bcfg.prior_gyro_bias_sigma = 0.005;
  bcfg.prior_gyro_z_bias_sigma = 0.005;
  bievr::LiorfBackend backend(bcfg);

  // Verify strict 1/N point-count invariance and exact zero Roll/Pitch torque.
  {
    bievr::Pointcloud scan_dense = scan;
    bievr::Pointcloud scan_sparse;
    for (size_t i = 0; i < scan.size(); i += 4) scan_sparse.push_back(scan[i]);
    bievr::PosePriorTerm pt;
    pt.enabled = true;
    pt.pose = bievr::Transform::Identity();
    pt.information = bievr::Matrix66::Identity() * 1e2;
    pt.gravity_dir_world = bievr::V3(0.0, 0.0, 1.0);
    pt.frame_sigma_m = 0.005;
    bievr::RegistrationConfig rcfg;
    rcfg.optimization_mode = 0;
    bievr::LsqRegistration reg_d(map, scan_dense, rcfg, nullptr, {}, pt);
    bievr::LsqRegistration reg_s(map, scan_sparse, rcfg, nullptr, {}, pt);
    reg_d.computeTransformation(pt.pose);
    reg_s.computeTransformation(pt.pose);
    const double tr_d = reg_d.lastLidarH().bottomRightCorner<3, 3>().trace();
    const double tr_s = reg_s.lastLidarH().bottomRightCorner<3, 3>().trace();
    const double expected_tr = 1.0 / (pt.frame_sigma_m * pt.frame_sigma_m);
    EXPECT_TRUE(std::abs(tr_d - expected_tr) / expected_tr < 0.05);
    EXPECT_TRUE(std::abs(tr_s - expected_tr) / expected_tr < 0.05);
    // Exact zero Roll/Pitch (indices 0, 1 when g_I = [0, 0, 1]) in H_commit and b_commit
    bievr::Vector6 e_roll = bievr::Vector6::Zero();
    bievr::Vector6 e_pitch = bievr::Vector6::Zero();
    e_roll(0) = 1.0;
    e_pitch(1) = 1.0;
    EXPECT_TRUE((reg_d.lastLidarH() * e_roll).norm() < 1e-10);
    EXPECT_TRUE((reg_d.lastLidarH() * e_pitch).norm() < 1e-10);
    EXPECT_TRUE(std::abs(reg_d.lastLidarB().dot(e_roll)) < 1e-10);
    EXPECT_TRUE(std::abs(reg_d.lastLidarB().dot(e_pitch)) < 1e-10);
    std::cout << "[PASS] testTightPointCountInvarianceAndZeroTilt (tr_dense=" << tr_d
              << ", tr_sparse=" << tr_s << ", expected=" << expected_tr << ")\n";
  }

  bievr::State init_state;
  const uint64_t t0 = 1000000000ULL;
  backend.setInitialInertialState(t0, init_state, bievr::V3::Zero(), bievr::V3::Zero(),
                                  bievr::V3(0.0, 0.0, 1.0));

  const double true_bg_z = 0.003;  // rad/s
  bievr::BackendResult last_res;
  bievr::V3 cur_gravity_dir(0.0, 0.0, 1.0);
  double max_consistency_t = 0.0;
  double max_consistency_r = 0.0;
  for (int k = 0; k <= 120; ++k) {
    const uint64_t t_curr = t0 + static_cast<uint64_t>(k) * 100000000ULL;
    std::vector<bievr::ImuMeasurement> imu_batch;
    if (k > 0) {
      const uint64_t t_prev = t0 + static_cast<uint64_t>(k - 1) * 100000000ULL;
      for (int j = 1; j <= 10; ++j) {
        bievr::ImuMeasurement m;
        m.stamp = t_prev + static_cast<uint64_t>(j) * 10000000ULL;
        m.acc = bievr::V3(0.0, 0.0, bievr::kGMagnitude);
        m.gyro = bievr::V3(0.0, 0.0, true_bg_z);
        imu_batch.push_back(m);
      }
    }

    const bievr::PosePrior prior = backend.predictWithPrior(t_curr, imu_batch, init_state);
    bievr::PosePriorTerm prior_term;
    if (prior.valid) {
      prior_term.enabled = true;
      prior_term.pose = prior.pose;
      prior_term.information = prior.information;
      prior_term.gravity_dir_world = cur_gravity_dir;
      prior_term.frame_sigma_m = bcfg.tight_frame_sigma_m;
    }

    bievr::RegistrationConfig rcfg;
    rcfg.optimization_mode = 0;
    rcfg.huber_delta = 0.1;
    bievr::LsqRegistration reg(map, scan, rcfg, nullptr, {}, prior_term);
    const bievr::Transform T_opt =
        reg.computeTransformation(prior.valid ? prior.pose : bievr::Transform::Identity());

    const bievr::LinearizedResidualFactor lrf{T_opt, reg.lastLidarH(), reg.lastLidarB()};
    last_res = backend.updateWithResiduals(lrf, init_state);
    cur_gravity_dir = last_res.gravity_dir;
    EXPECT_TRUE(!last_res.reset_triggered);

    if (prior.valid) {
      const double dt = (last_res.pose.translation() - T_opt.translation()).norm();
      const bievr::Rotation dR = last_res.pose.rotation().transpose() * T_opt.rotation();
      const Eigen::AngleAxisd aa(dR);
      const bievr::V3 g_I = (T_opt.rotation().transpose() * cur_gravity_dir).normalized();
      const double dr_yaw = std::abs((aa.angle() * aa.axis()).dot(g_I));
      max_consistency_t = std::max(max_consistency_t, dt);
      max_consistency_r = std::max(max_consistency_r, dr_yaw);
    }
  }

  std::cout << "[INFO] testLiorfBackendTightCoupling6D (bg_z=" << last_res.gyro_bias.z()
            << " vs true=" << true_bg_z << ", max_schur_diff_t=" << max_consistency_t
            << "m, max_schur_diff_yaw=" << max_consistency_r << "rad)\n";
  EXPECT_TRUE(last_res.pose.translation().norm() < 0.01);
  EXPECT_TRUE(std::abs(last_res.gyro_bias.z() - true_bg_z) < 5e-4);
  EXPECT_TRUE(max_consistency_t < 2e-3);
  EXPECT_TRUE(max_consistency_r < 1e-3);
  std::cout << "[PASS] testLiorfBackendTightCoupling6D\n";
}

}  // namespace

int main() {
  testSurfaceSamplingExactGradient();
  testTunnelClassifierInputVisualization();
  testBievrMapLocalCube();
  testLiorfBackend();
  testLiorfBackendTightCoupling6D();
  testAxisEstimatorPureEigen();
  testCrossSectionGridAndDilation();
  testGradePlaneGrid();
  testCurvedGradePlaneSurface();
  testSemanticInputVisualization();
  testProjectionWindowEndCapsFollowAxis();
  testProjectionWindowFrontExtensionFollowsArrow();
  testAxialRangeIncludesFilteredPoints();
  testSlopeFrameAxisVisualization();
  testProjectionSectionPlaneGeometry();
  testProjectionGridMeshAndSegmentationImage();
  testFrontSectionProjection();
  testLsqRegistrationModes();
  std::cout << "ALL CORE UNIT TESTS PASSED.\n";
  return 0;
}
