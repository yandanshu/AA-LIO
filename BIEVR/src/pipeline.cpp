#include "bievr_lio/pipeline.h"

#include <Eigen/Eigenvalues>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "bievr_lio/timing.h"
#include "bievr_lio/tunnel/visualization.h"
#include "bievr_lio/undistort.h"
#include "bievr_lio/utils.h"

namespace bievr {

Pipeline::Pipeline(const Config& config) : config_(config) {
  config_.map.intensity = config_.intensity.enabled;
  map_ = std::make_shared<BIEVRMap>(config_.map);
  if (config_.intensity.enabled) {
    intensity_processor_ = std::make_unique<IntensityProcessor>(config_.intensity);
  }

  if (config_.backend_type == "liorf") {
    backend_ = std::make_unique<LiorfBackend>(config_.liorf_backend);
  } else if (config_.backend_type == "ceres") {
    backend_ = std::make_unique<CeresWindowBackend>(config_.ceres_backend);
  } else {
    throw std::invalid_argument("Unsupported backend.type: " + config_.backend_type);
  }

  if (config_.tunnel.enabled) {
    tunnel_switch_ = std::make_unique<tunnel::TunnelSwitch>(config_.tunnel.switcher);
    axis_estimator_ = std::make_unique<tunnel::AxisEstimator>(config_.tunnel.axis);
    if (config_.tunnel.semantic.enabled) {
      semantic_filter_ = std::make_unique<tunnel::SemanticFilter>(config_.tunnel.semantic);
    }
  }

  dashboard_.title = "AA-LIO";

  if (!config_.log_path.empty()) {
    const auto parent = std::filesystem::path(config_.log_path).parent_path();
    if (!parent.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(parent, ec);
      if (ec) LOG(E, "Error creating trajectory directory: " << ec.message());
    }
    LOG(I, "Logging trajectory to " << config_.log_path);
    tum_log_ = std::make_shared<std::ofstream>(config_.log_path, std::ios::trunc);
    if (!tum_log_->is_open()) LOG(E, "Error opening trajectory file: " << config_.log_path);
  }

  if (config_.stage_timing_csv && !config_.log_path.empty()) {
    std::filesystem::path path(config_.log_path);
    path.replace_extension("");
    path += "_timing.csv";
    timing_csv_ = std::make_shared<std::ofstream>(path, std::ios::trunc);
    if (timing_csv_->is_open()) {
      *timing_csv_ << "frame,timestamp_s,input_ms,imu_predict_ms,undistort_ms,switch_ms,"
                      "map_crop_ms,axis_ms,semantic_ms,sampling_ms,registration_ms,backend_ms,"
                      "map_insert_ms,publish_ms,total_ms\n";
      LOG(I, "Stage timing CSV: " << path.string());
    } else {
      timing_csv_.reset();
    }
  }

  if (config_.print_dashboard && !config_.dashboard_ascii_path.empty()) {
    std::ifstream ascii_file(config_.dashboard_ascii_path);
    if (ascii_file.is_open()) {
      const std::string indent(6, ' ');
      std::string line;
      std::ostringstream art;
      while (std::getline(ascii_file, line)) art << indent << line << "\n";
      dashboard_.ascii = art.str();
    }
  }
  if (config_.print_dashboard) {
    printDashboardBanner(dashboard_.ascii, dashboard_.title + "  WAITING FOR DATA");
  }
}

void Pipeline::processFrame(const std::vector<ImuMeasurement>& imu_data,
                            const StampedIntensityPointcloud& points_L) {
  timing::Timer step_timer("step");
  using Clock = std::chrono::steady_clock;
  auto stage_t = Clock::now();
  std::array<double, 12> stage_ms{};
  size_t next_stage = 0;
  const auto mark = [&]() {
    const auto now = Clock::now();
    stage_ms.at(next_stage++) = std::chrono::duration<double, std::milli>(now - stage_t).count();
    stage_t = now;
  };

  if (imu_data.empty()) {
    LOG(W, "No IMU data to process.");
    return;
  }
  latest_gyro_ = imu_data.back().gyro;

  // 1. Intensity preprocessing (preserves original `points_L` for raw reflectivity).
  StampedIntensityPointcloud points_processed_L;
  if (intensity_processor_) {
    timing::Timer t("00_intensity");
    Intensities filtered_intensities;
    intensity_processor_->process(points_L, filtered_intensities);
    points_processed_L = points_L;
    points_processed_L.intensities() = filtered_intensities;
  }
  const StampedIntensityPointcloud& points_input_L =
      intensity_processor_ ? points_processed_L : points_L;

  // 2. Range filtering with exact index map back into raw `points_L`.
  timing::Timer filter_timer("01_filter");
  StampedIntensityPointcloud points_filtered_L;
  std::vector<size_t> range_indices;
  filterMinMaxRange(points_input_L, points_filtered_L, config_.preprocess.min_range,
                    config_.preprocess.max_range, &range_indices);
  const StampedIntensityPointcloud& filtered_L = points_filtered_L;
  const TimeView times = filtered_L.times();
  const IntensityView intensities = filtered_L.intensities();
  const Pointcloud points_filtered_I = transformPoints(config_.T_I_L, filtered_L);
  filter_timer.Stop();
  mark();  // input

  if (phase_ == Phase::NeedBias) {
    if (!initializeBias(imu_data, points_filtered_I, intensities)) return;
  }

  std::vector<ImuMeasurement> imu_scaled;
  const std::vector<ImuMeasurement>* imu_ptr = &imu_data;
  if (imu_acc_scale_ != 1.0) {
    imu_scaled = imu_data;
    for (auto& sample : imu_scaled) sample.acc *= imu_acc_scale_;
    imu_ptr = &imu_scaled;
  }
  const std::vector<ImuMeasurement>& imu = *imu_ptr;

  const State& x_i = recent_states_.rbegin()->second;
  const Header header{points_filtered_L.end_stamp, static_cast<uint32_t>(x_i.id + 1),
                      config_.map_frame};

  // 3. IMU propagation.
  timing::Timer preint_timer("02_preint");
  ImuIntegratorPtr imu_integrator =
      std::make_shared<ImuIntegrator>(config_.imu, acc_bias_, gyro_bias_);
  imu_integrator->integrate(imu);
  const V3 G = gravity_dir_ * kGMagnitude;
  State x_j_pred;
  imu_integrator->predict(x_i.quat, x_i.p, x_i.v, G, x_j_pred.quat, x_j_pred.p, x_j_pred.v);
  preint_timer.Stop();
  mark();  // imu_predict

  if (points_filtered_I.empty()) {
    LOG(W, "No pointcloud data to process.");
    recordState(imu.back().stamp, x_j_pred.quat, x_j_pred.p, x_j_pred.v);
    publishLatestState(header);
    return;
  }

  // 4. Motion undistortion.
  timing::Timer undist_timer("03_undistortion");
  Pointcloud points_undistorted_I;
  undistortCloud(imu_integrator, x_i, points_filtered_I, times, points_filtered_L.stamp, G,
                 points_undistorted_I);
  undist_timer.Stop();
  mark();  // undistort

  const Transform T_W_I_init(x_j_pred.quat, x_j_pred.p);
  if (phase_ == Phase::NeedMap) {
    tryInitMap(imu.back().stamp, x_j_pred, T_W_I_init, points_undistorted_I, intensities, header);
    return;
  }

  // 5. Tunnel switch (Goal 3).
  const double scan_end_s = nsToS(points_filtered_L.end_stamp);
  tunnel::TunnelSwitch::State switch_state;
  RasterImage classifier_input;
  const bool publish_classifier_input =
      tunnel_switch_ && tunnel_switch_->mode() == "classifier" && config_.publish_tunnel_viz &&
      hasImageSubscribers("tunnel/classifier/input");
  if (tunnel_switch_) {
    timing::Timer switch_timer("03b_tunnel_switch");
    switch_state = tunnel_switch_->update(
        points_filtered_L, scan_end_s, config_.preprocess.max_range,
        publish_classifier_input ? &classifier_input : nullptr);
    if (publish_classifier_input && classifier_input.width > 0) {
      publish(classifier_input, header, "tunnel/classifier/input");
    }
  }
  const bool tunnel_active = config_.tunnel.enabled && switch_state.active;
  mark();  // switch

  // 6. Sliding local-cube map crop.
  const auto crop_stats = map_->cropAround(T_W_I_init.translation());
  if (crop_stats.moved) {
    LOG(I, "Local map crop: removed=" << crop_stats.removed_voxels
                                      << " remaining=" << crop_stats.voxel_count);
  }
  mark();  // map_crop

  // 7. Tunnel axis estimation (Goal 4).
  tunnel::AxisEstimate axis;
  if (tunnel_active && axis_estimator_) {
    axis = axis_estimator_->estimate(points_undistorted_I, T_W_I_init, scan_end_s, recent_states_,
                                     config_.T_I_L);
  }
  mark();  // axis

  const V3 sensor_origin_W = T_W_I_init * config_.T_I_L * Point::Zero();
  double min_axial_m = std::numeric_limits<double>::quiet_NaN();
  double max_axial_m = std::numeric_limits<double>::quiet_NaN();
  if (tunnel_active && axis.valid) {
    for (size_t i = 0; i < points_undistorted_I.size(); ++i) {
      const Point point_I = points_undistorted_I[i];
      const Point point_W = T_W_I_init * point_I;
      if (!point_W.allFinite()) continue;
      const double s = (point_W - sensor_origin_W).dot(axis.axis_W);
      if (!std::isfinite(s)) continue;
      min_axial_m = std::isfinite(min_axial_m) ? std::min(min_axial_m, s) : s;
      max_axial_m = std::isfinite(max_axial_m) ? std::max(max_axial_m, s) : s;
    }
  }
  std::optional<tunnel::SectionBasis> local_axis_frame;
  if (tunnel_active && axis.valid) {
    try {
      local_axis_frame = tunnel::makeSectionBasis(sensor_origin_W, axis.axis_W, gravity_dir_,
                                                  axis.field.curvature(), 0.0,
                                                  min_axial_m, max_axial_m);
    } catch (const std::exception& e) {
      LOG(W, "Curved tunnel axis frame unavailable: " << e.what());
    }
  }

  // 8. Semantic cross-section filtering (Goal 5).
  tunnel::SemanticFilterResult semantic_res;
  std::optional<tunnel::SectionBasis> projection_basis;
  const bool need_grid =
      tunnel_active && axis.valid &&
      ((semantic_filter_ != nullptr) || (force_cross_section_grid_ && frame_observer_ != nullptr));
  if (need_grid) {
    const auto raw_intensities = points_L.intensities();
    std::vector<double> raw_reflectivity(points_undistorted_I.size(),
                                         std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < range_indices.size(); ++i) {
      raw_reflectivity[i] =
          config_.reflectivity_scale * raw_intensities(static_cast<Eigen::Index>(range_indices[i]));
    }
    const double raw_curvature = axis.field.curvature();
    if (semantic_filter_) {
      semantic_res = semantic_filter_->filterScan(
          points_undistorted_I, intensities, raw_reflectivity, T_W_I_init, sensor_origin_W,
          axis.axis_W, gravity_dir_, !skip_semantic_inference_, raw_curvature,
          min_axial_m, max_axial_m);
      projection_basis = semantic_res.section_basis;
      if (config_.publish_tunnel_viz) {
        publish(semantic_res.mask_image, header, "tunnel/semantic/mask");
        if (semantic_res.grid && hasImageSubscribers("tunnel/semantic/segmentation")) {
          publish(tunnel::makeSemanticSegmentationImage(
                      *semantic_res.grid, semantic_res.mask_image, semantic_res.valid),
                  header, "tunnel/semantic/segmentation");
        }
        if (semantic_res.grid && hasImageSubscribers("tunnel/semantic/input")) {
          publish(tunnel::makeSemanticInputImage(*semantic_res.grid), header,
                 "tunnel/semantic/input");
        }
      }
    } else {
      try {
        const auto& sc = config_.tunnel.semantic;
        const double eff_curvature =
            (sc.curved_projection && std::isfinite(raw_curvature))
                ? std::clamp(raw_curvature, -sc.max_curvature_inv_m, sc.max_curvature_inv_m)
                : 0.0;
        const auto basis = tunnel::makeSectionBasis(sensor_origin_W, axis.axis_W, gravity_dir_,
                                                    eff_curvature, sc.max_axial_range_m,
                                                    min_axial_m, max_axial_m);
        projection_basis = basis;
        semantic_res.grid =
            tunnel::buildCrossSectionGrid(points_undistorted_I, raw_reflectivity, T_W_I_init, basis);
      } catch (const std::exception& e) {
        LOG(W, "Cross-section grid unavailable: " << e.what());
      }
    }
  } else if (semantic_filter_ && config_.publish_tunnel_viz) {
    publish(tunnel::SemanticFilter::emptyMaskImage(), header, "tunnel/semantic/mask");
  }

  const bool semantic_filtered = semantic_res.filtered;
  const Pointcloud& clean_scan_I =
      semantic_filtered ? semantic_res.kept_points_I : points_undistorted_I;
  mark();  // semantic

  // 9. Source sampling (informed geometric + intensity).
  timing::Timer samp_timer("04_sampling");
  SourceSamples samples;
  if (semantic_filtered) {
    const IntensityView kept_view(semantic_res.kept_intensities.data(),
                                  static_cast<Eigen::Index>(semantic_res.kept_intensities.size()),
                                  Eigen::InnerStride<>(1));
    sampleSource(clean_scan_I, kept_view, T_W_I_init, samples);
  } else {
    sampleSource(clean_scan_I, intensities, T_W_I_init, samples);
  }
  samp_timer.Stop();
  mark();  // sampling

  // 10. Scan-to-map registration & 11. Inertial backend fusion.
  const bool tight_coupling = backend_->supportsTightCoupling();
  PosePrior imu_prior;
  if (tight_coupling) {
    imu_prior = backend_->predictWithPrior(imu.back().stamp, imu, x_j_pred);
  }

  timing::Timer reg_timer("05_registration");
  RegistrationConfig reg_cfg = config_.registration;
  TunnelGroupingContext grouping;
  if (tunnel_active && axis.valid) {
    reg_cfg.optimization_mode = config_.tunnel.registration_mode;
    grouping.enabled = (reg_cfg.optimization_mode == 1 || reg_cfg.optimization_mode == 2);
    grouping.axis_world = axis.axis_W;
    if (local_axis_frame) {
      grouping.axis_origin_world = local_axis_frame->origin_W;
      grouping.axis_lateral_world = local_axis_frame->lateral_W;
      grouping.curvature = local_axis_frame->curvature;
    } else {
      grouping.axis_lateral_world = grouping.axis_world.unitOrthogonal();
    }
    grouping.axial_angle_threshold_deg = config_.tunnel.axial_angle_threshold_deg;
    grouping.min_axial_points = config_.tunnel.min_axial_points;
    grouping.max_axial_weight = config_.tunnel.max_axial_weight;
  } else {
    reg_cfg.optimization_mode = 0;
  }

  PosePriorTerm prior_term;
  if (tight_coupling && imu_prior.valid) {
    prior_term.enabled = true;
    prior_term.gravity_preserving = config_.liorf_backend.gravity_preserving;
    prior_term.pose = imu_prior.pose;
    prior_term.information = imu_prior.information;
    prior_term.gravity_dir_world = gravity_dir_;
    prior_term.frame_sigma_m = config_.liorf_backend.tight_frame_sigma_m;
  }

  const Transform T_reg_init = prior_term.enabled ? prior_term.pose : T_W_I_init;
  LsqRegistration optimizer(*map_, samples.filtered, reg_cfg,
                            config_.intensity.enabled ? &samples.filtered_intensities : nullptr,
                            grouping, prior_term);
  const Transform T_W_I_icp = optimizer.computeTransformation(T_reg_init);
  const int n_effective = optimizer.numEffectivePoints();
  const int n_photo = config_.intensity.enabled ? optimizer.numPhotometricPoints() : -1;
  reg_timer.Stop();
  mark();  // registration

  // 11. Inertial backend update.
  timing::Timer back_timer("06_backend");
  BackendResult fused;
  if (tight_coupling) {
    std::optional<LinearizedResidualFactor> lidar_factor;
    if (n_effective > 0) {
      lidar_factor = LinearizedResidualFactor{T_W_I_icp, optimizer.lastLidarH(),
                                              optimizer.lastLidarB()};
    }
    fused = backend_->updateWithResiduals(lidar_factor, x_j_pred);
  } else {
    const std::optional<Transform> lidar_meas =
        n_effective > 0 ? std::optional<Transform>(T_W_I_icp) : std::nullopt;
    const std::optional<Matrix66> lidar_info =
        lidar_meas ? std::optional<Matrix66>(optimizer.computePoseInformation(
                         T_W_I_icp, config_.liorf_backend.lidar_surface_sigma_m,
                         config_.liorf_backend.lidar_bearing_sigma_deg))
                   : std::nullopt;
    fused = backend_->update(imu.back().stamp, imu, lidar_meas, lidar_info, x_j_pred,
                             imu_integrator, map_->size());
  }
  const Transform T_W_I = fused.pose;
  acc_bias_ = fused.acc_bias;
  gyro_bias_ = fused.gyro_bias;
  gravity_dir_ = fused.gravity_dir;
  recordState(imu.back().stamp, T_W_I.quaternion(), T_W_I.translation(), fused.velocity);
  back_timer.Stop();
  mark();  // backend

  // Keep the projection end on the same axial side as the visualized direction arrow.
  if (tunnel_active && axis.valid) {
    const double axial_speed = axis.axis_W.dot(fused.velocity);
    if (fused.velocity.norm() > 0.5 && std::abs(axial_speed) > 0.25) {
      axis_arrow_sign_ = axial_speed < 0.0 ? -1.0 : 1.0;
    }
  }

  constexpr double kFrontExtensionMeters = tunnel::kProjectionFrontExtensionMeters;
  std::optional<tunnel::SectionBasis> viz_basis = projection_basis;
  if (viz_basis) {
    // Fixed visualization axial length to avoid frame-to-frame jitter from far outlier points.
    constexpr double kVizFrontMeters = 80.0;
    const double back_m = (viz_basis->min_axial_m < -5.0) ? -40.0 : 0.0;
    if (axis_arrow_sign_ >= 0.0) {
      viz_basis->min_axial_m = back_m;
      viz_basis->max_axial_m = kVizFrontMeters;
    } else {
      viz_basis->min_axial_m = -kVizFrontMeters;
      viz_basis->max_axial_m = -back_m;
    }
  }
  if (config_.publish_tunnel_viz && hasSubscribers("tunnel/semantic/projection_window")) {
    Pointcloud window =
        viz_basis
            ? tunnel::makeProjectionWindowWireframe(*viz_basis, axis_arrow_sign_,
                                                    kFrontExtensionMeters)
            : Pointcloud{};
    publish(window, header, "tunnel/semantic/projection_window");
  }

  if (config_.publish_tunnel_viz &&
      hasMarkerSubscribers("tunnel/semantic/projection_plane")) {
    const TriangleList plane =
        viz_basis
            ? tunnel::makeProjectionVolumeWithPlane(*viz_basis, axis_arrow_sign_,
                                                    kFrontExtensionMeters)
            : TriangleList{};
    publish(plane, header, "tunnel/semantic/projection_plane");
  }

  if (config_.publish_tunnel_viz &&
      hasMarkerSubscribers("tunnel/semantic/projection_grid")) {
    const TriangleList grid_mesh =
        semantic_res.grid && viz_basis
            ? tunnel::makeProjectionGridMesh(*semantic_res.grid, *viz_basis,
                                             axis_arrow_sign_, kFrontExtensionMeters)
            : TriangleList{};
    publish(grid_mesh, header, "tunnel/semantic/projection_grid");
  }

  if (config_.publish_tunnel_viz &&
      hasSubscribers("tunnel/semantic/projection_points")) {
    Pointcloud projected_points;
    if (semantic_res.valid && viz_basis) {
      std::vector<size_t> section_indices;
      section_indices.reserve(semantic_res.removed_indices.size() +
                              semantic_res.kept_indices.size());
      section_indices.insert(section_indices.end(), semantic_res.removed_indices.begin(),
                             semantic_res.removed_indices.end());
      section_indices.insert(section_indices.end(), semantic_res.kept_indices.begin(),
                             semantic_res.kept_indices.end());
      projected_points = tunnel::projectPointsToFrontSection(
          points_undistorted_I, section_indices, T_W_I_init, *viz_basis,
          axis_arrow_sign_, kFrontExtensionMeters);
    }
    publish(projected_points, header, "tunnel/semantic/projection_points");
  }

  if (config_.publish_tunnel_viz && hasSubscribers("tunnel/semantic/filtered_points")) {
    Pointcloud removed_points_W;
    for (size_t i = 0; i < semantic_res.removed_points_I.size(); ++i) {
      removed_points_W.push_back(T_W_I * semantic_res.removed_points_I[i]);
    }
    publish(removed_points_W, header, "tunnel/semantic/filtered_points");
  }

  // 12. Map integration (semantically filtered cloud at fused pose).
  timing::Timer map_timer("07_map");
  const Pointcloud points_registered = T_W_I * clean_scan_I;
  std::vector<double> map_ranges;
  calculateRanges(clean_scan_I, map_ranges);
  if (config_.intensity.enabled) {
    if (semantic_filtered) {
      const IntensityView kept_view(semantic_res.kept_intensities.data(),
                                    static_cast<Eigen::Index>(semantic_res.kept_intensities.size()),
                                    Eigen::InnerStride<>(1));
      map_->integratePoints(points_registered, &map_ranges, &kept_view);
    } else {
      map_->integratePoints(points_registered, &map_ranges, &intensities);
    }
  } else {
    map_->integratePoints(points_registered, &map_ranges, nullptr);
  }
  map_timer.Stop();
  mark();  // map_insert

  // 13. Publishing, tunnel visualization, and decoupled frame observer.
  timing::Timer pub_timer("08_publish");
  if (config_.publish_tunnel_viz) {
    publishTunnelVisualizations(header, T_W_I, T_W_I_init, fused.velocity, samples,
                                points_undistorted_I, tunnel_active, switch_state.changed, axis,
                                local_axis_frame, optimizer);
  }
  if (semantic_filtered) {
    const IntensityView kept_view(semantic_res.kept_intensities.data(),
                                  static_cast<Eigen::Index>(semantic_res.kept_intensities.size()),
                                  Eigen::InnerStride<>(1));
    publishFrame(header, T_W_I, points_registered, samples, clean_scan_I, kept_view);
  } else {
    publishFrame(header, T_W_I, points_registered, samples, clean_scan_I, intensities);
  }
  if (hasSubscribers("points/full_scan")) {
    publish(T_W_I * points_undistorted_I, header, "points/full_scan");
  }
  if (frame_observer_) {
    FrameObservation obs;
    obs.stamp_ns = points_filtered_L.end_stamp;
    obs.seq = header.seq;
    obs.elapsed_s =
        scan_end_s - (tunnel_switch_ ? tunnel_switch_->timeOriginS() : 0.0);
    obs.tunnel_active = tunnel_active;
    obs.profile_interval_start_s = switch_state.profile_interval_start_s;
    obs.cross_section_grid = semantic_res.grid ? &(*semantic_res.grid) : nullptr;
    frame_observer_(obs);
  }
  pub_timer.Stop();
  mark();  // publish

  step_timer.Stop();

  if (timing_csv_) {
    const double total_ms = std::accumulate(stage_ms.begin(), stage_ms.end(), 0.0);
    *timing_csv_ << header.seq << ',' << std::fixed << std::setprecision(9) << scan_end_s;
    for (double ms : stage_ms) *timing_csv_ << ',' << ms;
    *timing_csv_ << ',' << total_ms << '\n';
  }
  if (tum_log_) {
    logTUM(scan_end_s, T_W_I);
  }
  if (config_.print_timing) {
    LOG(I, "Timings:\n" << timing::Timing::Print());
  }
  if (config_.print_dashboard) {
    printDashboard(dashboard_, header.stamp, T_W_I, fused.velocity, acc_bias_, gyro_bias_,
                   timing::Timing::GetMeanSeconds("step"), timing::Timing::GetMaxSeconds("step"),
                   n_effective, n_photo);
  }
}

bool Pipeline::initializeBias(const std::vector<ImuMeasurement>& imu_data,
                              const Pointcloud& points_I, const IntensityView& intensities) {
  if (!bias_initializer_) {
    bias_initializer_ =
        std::make_unique<BiasInitializer>(config_.imu.t_init, config_.imu.normalized);
  }
  for (const auto& imu : imu_data) {
    if (bias_initializer_->addMeasurement(imu)) break;
  }
  if (!bias_initializer_->isReady()) return false;

  // Goal 2: single unambiguous zero-initial-bias switch.
  if (config_.imu.zero_initial_bias) {
    acc_bias_.setZero();
    gyro_bias_.setZero();
  } else {
    acc_bias_ = bias_initializer_->accBias();
    gyro_bias_ = bias_initializer_->gyroBias();
  }
  imu_acc_scale_ = bias_initializer_->accScale();
  const Rotation R_est = bias_initializer_->initialOrientation();
  bias_initializer_.reset();

  const V3 euler = R_est.eulerAngles(2, 1, 0);
  LOG(I, "Bias initialized (zero_initial_bias=" << (config_.imu.zero_initial_bias ? "true" : "false")
                                                << "): ba=" << acc_bias_.transpose()
                                                << " bg=" << gyro_bias_.transpose()
                                                << " pitch_deg=" << (180.0 / M_PI) * euler[1]
                                                << " roll_deg=" << (180.0 / M_PI) * euler[2]);

  State x_init{0, Quaternion(R_est), V3::Zero(), V3::Zero()};
  recordState(imu_data.back().stamp, x_init.quat, x_init.p, x_init.v);
  backend_->setInitialInertialState(imu_data.back().stamp, x_init, acc_bias_, gyro_bias_,
                                    gravity_dir_);

  if (points_I.empty()) {
    phase_ = Phase::NeedMap;
  } else {
    const Transform T_W_I_init(x_init.quat, x_init.p);
    std::vector<double> ranges;
    calculateRanges(points_I, ranges);
    map_->integratePoints(T_W_I_init * points_I, &ranges,
                          config_.intensity.enabled ? &intensities : nullptr);
    phase_ = Phase::Running;
  }
  return true;
}

void Pipeline::tryInitMap(uint64_t stamp, const State& x_pred, const Transform& T_W_I_init,
                          const Pointcloud& undistorted_I, const IntensityView& intensities,
                          const Header& header) {
  if (undistorted_I.size() < config_.min_points_for_map_init) return;
  const Pointcloud registered = T_W_I_init * undistorted_I;
  std::vector<double> ranges;
  calculateRanges(undistorted_I, ranges);
  map_->integratePoints(registered, &ranges, config_.intensity.enabled ? &intensities : nullptr);
  recordState(stamp, x_pred.quat, x_pred.p, x_pred.v);
  backend_->setInitialInertialState(stamp, recent_states_.rbegin()->second, acc_bias_, gyro_bias_,
                                    gravity_dir_);
  publishLatestState(header);
  publish(IntensityPointcloud(registered, intensities), header, "points/registered");
  if (map_->size() > config_.map_size_running_threshold) {
    phase_ = Phase::Running;
  }
}

void Pipeline::sampleSource(const Pointcloud& undistorted_I, const IntensityView& intensities,
                            const Transform& T_W_I_init, SourceSamples& samples) const {
  Pointcloud source_down;
  std::vector<size_t> down_indices;
  voxelDownsample(undistorted_I, source_down, config_.preprocess.downsample_resolution,
                  &down_indices);

  std::vector<size_t> coarse_indices, fine_indices;
  if (config_.preprocess.informed_sampling) {
    sampleInformed(*map_, T_W_I_init, source_down, samples.coarse, samples.fine,
                   config_.preprocess.downsample_resolution, config_.informed_sample_count,
                   &coarse_indices, &fine_indices);
    samples.filtered = samples.fine + samples.coarse;
  } else {
    samples.filtered = source_down;
  }
  if (!config_.intensity.enabled) return;

  std::vector<double> down_intensities(source_down.size());
  for (size_t i = 0; i < source_down.size(); ++i) {
    down_intensities[i] = intensities(static_cast<Eigen::Index>(down_indices[i]));
  }
  std::vector<size_t> intensity_indices;
  sampleIntensity(*map_, T_W_I_init, source_down, down_intensities, config_.intensity,
                  intensity_indices, &samples.intensity_info);

  constexpr size_t kNotSampled = std::numeric_limits<size_t>::max();
  std::vector<size_t> position(source_down.size(), kNotSampled);
  if (config_.preprocess.informed_sampling) {
    for (size_t i = 0; i < fine_indices.size(); ++i) position[fine_indices[i]] = i;
    for (size_t i = 0; i < coarse_indices.size(); ++i) {
      position[coarse_indices[i]] = fine_indices.size() + i;
    }
  } else {
    for (size_t i = 0; i < position.size(); ++i) position[i] = i;
  }

  size_t n_points = samples.filtered.size();
  size_t n_new = 0;
  for (const size_t idx : intensity_indices) {
    if (position[idx] == kNotSampled) ++n_new;
  }
  samples.filtered.resize(n_points + n_new);
  samples.filtered_intensities.assign(n_points + n_new, kInvalidIntensity);
  samples.intensity.resize(intensity_indices.size());
  samples.intensity_values.resize(intensity_indices.size());
  for (size_t i = 0; i < intensity_indices.size(); ++i) {
    const size_t idx = intensity_indices[i];
    if (position[idx] == kNotSampled) {
      position[idx] = n_points++;
      samples.filtered[position[idx]] = source_down[idx];
    }
    samples.filtered_intensities[position[idx]] = down_intensities[idx];
    samples.intensity[i] = source_down[idx];
    samples.intensity_values[i] = down_intensities[idx];
  }
}

void Pipeline::recordState(uint64_t stamp, const Quaternion& quat, const V3& p, const V3& v) {
  if (recent_states_.find(stamp) != recent_states_.end()) return;
  recent_states_[stamp] = State{seq_counter_++, quat, p, v};
  const Transform pose(quat, p);
  constexpr double kTrajectorySpacingM = 0.05;
  if (config_.publish_tunnel_viz &&
      (trajectory_.poses.empty() ||
       (pose.translation() - trajectory_.poses.back().translation()).squaredNorm() >=
           kTrajectorySpacingM * kTrajectorySpacingM)) {
    trajectory_.poses.push_back(pose);
  }
  const double oldest_s = nsToS(stamp) - std::max(10.0, config_.ceres_backend.window_s);
  if (oldest_s < 0.0) return;
  const uint64_t oldest_ns = sToNs(oldest_s);
  for (auto it = recent_states_.begin(); it != recent_states_.end();) {
    if (it->first >= oldest_ns) break;
    it = recent_states_.erase(it);
  }
}

bool Pipeline::anySubscribers(std::initializer_list<const char*> topics) const {
  if (!pointcloud_has_subscribers_) return true;
  for (const char* topic : topics) {
    if (pointcloud_has_subscribers_(topic)) return true;
  }
  return false;
}

void Pipeline::publishTunnelVisualizations(const Header& header, const Transform& T_W_I,
                                           const Transform& T_W_I_init, const V3& velocity_W,
                                           const SourceSamples& samples,
                                           const Pointcloud& full_scan_points_I,
                                           bool tunnel_active, bool tunnel_changed,
                                           const tunnel::AxisEstimate& axis,
                                           const std::optional<tunnel::SectionBasis>& local_axis_frame,
                                           const LsqRegistration& optimizer) {
  if (hasPathSubscribers("path")) {
    publish(trajectory_, header, "path");
  }

  if (hasMarkerSubscribers("tunnel/slope_plane")) {
    TriangleList surface;
    if (tunnel_active && axis.valid) {
      const Transform T_W_fit = T_W_I * axis.T_I_fit * axis.T_fit_axis;
      const auto [min_s, max_s] =
          tunnel::axialRangeInFitFrame(full_scan_points_I, T_W_I, T_W_fit);
      surface = tunnel::makeCurvedGradePlaneSurface(axis.field, T_W_fit, min_s, max_s);
    }
    publish(surface, header, "tunnel/slope_plane");
  }

  constexpr double kSlopeFrameAxisLengthM = 2.0;
  for (int axis_index = 0; axis_index < 3; ++axis_index) {
    const char* topic = axis_index == 0 ? "tunnel/slope_frame/x"
                        : axis_index == 1 ? "tunnel/slope_frame/y"
                                          : "tunnel/slope_frame/z";
    if (!hasMarkerSubscribers(topic)) continue;
    LineSegments axis_lines;
    if (tunnel_active && axis.valid && axis.slope_fit_used) {
      const Transform T_W_slope = T_W_I * axis.T_I_fit * axis.T_fit_axis;
      axis_lines = tunnel::makeCoordinateFrameAxis(T_W_slope, axis_index,
                                                   kSlopeFrameAxisLengthM);
    }
    publish(axis_lines, header, topic);
  }

  // Axial residual stats + RViz text marker.
  const int axial_count = optimizer.numAxialPoints();
  const int geom_count = axial_count + optimizer.numNonaxialPoints();
  const bool stats_valid = tunnel_active && geom_count > 0;
  publish(V3(axial_count, geom_count, stats_valid ? 1.0 : 0.0), header,
          "tunnel/axial_residual_stats");
  DiagnosticText ratio_text;
  if (stats_valid) {
    std::ostringstream label;
    label << "Axial geometric residuals: " << std::fixed << std::setprecision(1)
          << (100.0 * axial_count / geom_count) << "% (" << axial_count << "/" << geom_count << ")";
    ratio_text.text = label.str();
    ratio_text.position = T_W_I.translation() + V3(0.0, 0.0, 3.0);
  }
  publish(ratio_text, header, "tunnel/axial_residual_ratio");

  // Intensity weak-direction lines (zero-cost if unsubscribed).
  if (config_.intensity.enabled) {
    const auto& info = samples.intensity_info;
    for (int k = 0; k < 2; ++k) {
      const char* topic = (k == 0) ? "intensity/weak_direction_1" : "intensity/weak_direction_2";
      if (!hasSubscribers(topic)) continue;
      Pointcloud line;
      if (k < info.num_target_directions && info.num_observed_voxels > 0) {
        line = tunnel::makeWeakDirectionLine(T_W_I.translation(), info.eigenvectors.col(k));
      }
      publish(line, header, topic);
    }
  }

  // Classified scan/map surface clouds (reuses surface_sampling.h; zero-cost if unsubscribed).
  if (anySubscribers({"points/filtered_nonaxial", "points/filtered_axial",
                      "points/filtered_invalid", "tunnel/scan_axial", "tunnel/scan_nonaxial",
                      "tunnel/map_axial", "tunnel/map_nonaxial"})) {
    const auto clouds = tunnel::classifySurfacePoints(
        *map_, samples.filtered, T_W_I, local_axis_frame,
        config_.tunnel.axial_angle_threshold_deg);
    if (hasSubscribers("points/filtered_nonaxial"))
      publish(clouds.nonaxial_points, header, "points/filtered_nonaxial");
    if (hasSubscribers("points/filtered_axial"))
      publish(clouds.axial_points, header, "points/filtered_axial");
    if (hasSubscribers("points/filtered_invalid"))
      publish(clouds.invalid_points, header, "points/filtered_invalid");
    if (local_axis_frame) {
      if (hasSubscribers("tunnel/scan_axial"))
        publish(clouds.axial_points, header, "tunnel/scan_axial");
      if (hasSubscribers("tunnel/scan_nonaxial"))
        publish(clouds.nonaxial_points, header, "tunnel/scan_nonaxial");
      if (hasSubscribers("tunnel/map_axial"))
        publish(clouds.map_axial_points, header, "tunnel/map_axial");
      if (hasSubscribers("tunnel/map_nonaxial"))
        publish(clouds.map_nonaxial_points, header, "tunnel/map_nonaxial");
    }
  }

  // Estimated axis curve and cylindrical samples.
  if (anySubscribers({"tunnel/cylindrical_before", "tunnel/cylindrical_after",
                      "tunnel/estimated_axis"})) {
    if (tunnel_active && axis.valid) {
      const Transform T_W_fit = T_W_I * axis.T_I_fit * axis.T_fit_axis;
      const double axial_speed = axis.axis_W.dot(velocity_W);
      if (velocity_W.norm() > 0.5 && std::abs(axial_speed) > 0.25) {
        axis_arrow_sign_ = axial_speed < 0.0 ? -1.0 : 1.0;
      }
      if (hasSubscribers("tunnel/cylindrical_before"))
        publish(T_W_fit * axis.sampled_before, header, "tunnel/cylindrical_before");
      if (hasSubscribers("tunnel/cylindrical_after"))
        publish(T_W_fit * axis.sampled_after, header, "tunnel/cylindrical_after");
      if (hasSubscribers("tunnel/estimated_axis")) {
        const auto [fit_min, fit_max] =
            tunnel::axialRangeInFitFrame(full_scan_points_I, T_W_I, T_W_fit);
        constexpr double kVizFrontMeters = 80.0;
        const double back_m = (fit_min < -5.0) ? -40.0 : 0.0;
        const double axis_min = (axis_arrow_sign_ >= 0.0) ? back_m : -kVizFrontMeters;
        const double axis_max = (axis_arrow_sign_ >= 0.0) ? kVizFrontMeters : -back_m;
        publish(tunnel::makeAxisCurve(axis.field, T_W_fit, 0.0, axis_arrow_sign_,
                                      axis_min, axis_max),
                header, "tunnel/estimated_axis");
      }
    } else if (tunnel_changed && !tunnel_active) {
      const Pointcloud empty;
      for (const char* topic : {"tunnel/cylindrical_before", "tunnel/cylindrical_after",
                                "tunnel/estimated_axis", "tunnel/scan_axial",
                                "tunnel/scan_nonaxial", "tunnel/map_axial",
                                "tunnel/map_nonaxial"}) {
        if (hasSubscribers(topic)) publish(empty, header, topic);
      }
    }
  }
}

void Pipeline::publishFrame(const Header& header, const Transform& T_W_I,
                            const Pointcloud& registered, const SourceSamples& samples,
                            const Pointcloud& undistorted_I, const IntensityView& intensities) {
  if (config_.publish_all_clouds) {
    publishDebugClouds(samples, undistorted_I, intensities, T_W_I, header);
  }
  if (anySubscribers({"points/registered"})) {
    publish(IntensityPointcloud(registered, intensities), header, "points/registered");
  }
  publishLatestState(header);
}

void Pipeline::publishLatestState(const Header& header) {
  if (recent_states_.empty()) return;
  const State& latest = recent_states_.rbegin()->second;
  Odometry odom;
  odom.pose = Transform(latest.quat, latest.p);
  odom.linear_velocity = latest.quat.conjugate() * latest.v;
  odom.angular_velocity = latest_gyro_;
  publish(odom, header, "odom", config_.body_frame);
  publish(acc_bias_, header, "bias/acc");
  publish(gyro_bias_, header, "bias/gyro");
}

void Pipeline::publishDebugClouds(const SourceSamples& samples, const Pointcloud& undistorted_I,
                                  const IntensityView& intensities, const Transform& T_W_I,
                                  const Header& header) {
  publish(T_W_I * samples.fine, header, "points/fine");
  publish(T_W_I * samples.coarse, header, "points/coarse");
  publish(T_W_I * samples.filtered, header, "points/effective");
  if (config_.intensity.enabled) {
    const IntensityView iv(samples.intensity_values.data(),
                           static_cast<Eigen::Index>(samples.intensity_values.size()),
                           Eigen::InnerStride<>(1));
    publish(IntensityPointcloud(T_W_I * samples.intensity, iv), header, "points/intensity");
    publish(intensityVoxelCloud(samples.intensity_info.intensity_voxels), header,
            "map/intensity_voxels");
  }
  Header body_header = header;
  body_header.frame = config_.body_frame;
  publish(IntensityPointcloud(undistorted_I, intensities), body_header, "points/undistorted");
}

IntensityPointcloud Pipeline::intensityVoxelCloud(const std::vector<size_t>& voxel_hashes) const {
  std::vector<IntensityPoint> points;
  for (const size_t hash : voxel_hashes) {
    const Voxel* voxel = map_->getVoxel(hash);
    if (!voxel) continue;
    const Transform T_W_C = voxel->T_C_W_.inverse();
    for (int v = 0; v < voxel->intensity_weights_.rows(); ++v) {
      for (int u = 0; u < voxel->intensity_weights_.cols(); ++u) {
        if (voxel->intensity_weights_(v, u) <= 0.0f) continue;
        const Point p_W = T_W_C * Point(u * map_->pixel_size, v * map_->pixel_size,
                                        voxel->bump_smoothed_(v, u));
        IntensityPoint pt;
        pt << p_W, voxel->intensity_smoothed_(v, u);
        points.push_back(pt);
      }
    }
  }
  IntensityPointcloud cloud;
  cloud.resize(points.size());
  for (size_t i = 0; i < points.size(); ++i) cloud[i] = points[i];
  return cloud;
}

bool Pipeline::saveMap() const {
  if (config_.map_path.empty()) return false;
  std::vector<float> data;
  const double pixel_size = map_->pixel_size;
  map_->forEachVoxel([&](const Voxel& voxel) {
    const Transform T_W_C = voxel.T_C_W_.inverse();
    const bool has_intensity = voxel.intensity_weights_.size() > 0;
    for (int v = 0; v < voxel.bump_weights_.rows(); ++v) {
      for (int u = 0; u < voxel.bump_weights_.cols(); ++u) {
        if (voxel.bump_weights_(v, u) <= 0.0f) continue;
        const Point p_W =
            T_W_C * Point(u * pixel_size, v * pixel_size, voxel.bump_smoothed_(v, u));
        const float intensity = (has_intensity && voxel.intensity_weights_(v, u) > 0.0f)
                                    ? voxel.intensity_smoothed_(v, u)
                                    : 0.0f;
        data.insert(data.end(), {static_cast<float>(p_W.x()), static_cast<float>(p_W.y()),
                                 static_cast<float>(p_W.z()), intensity});
      }
    }
  });
  std::ofstream file(config_.map_path, std::ios::binary | std::ios::trunc);
  if (!file.is_open()) {
    LOG(E, "Could not open " << config_.map_path << " to save the map.");
    return false;
  }
  const size_t n_points = data.size() / 4;
  file << "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity\n"
       << "SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH " << n_points << "\nHEIGHT 1\n"
       << "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS " << n_points << "\nDATA binary\n";
  file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
  LOG(I, "Saved map with " << n_points << " points to " << config_.map_path);
  return true;
}

void Pipeline::logTUM(double timestamp_s, const Transform& pose) {
  if (!tum_log_ || !tum_log_->is_open()) return;
  const Quaternion q(pose.linear());
  const V3& t = pose.translation();
  (*tum_log_) << std::fixed << std::setprecision(9) << timestamp_s << " " << t.x() << " " << t.y()
              << " " << t.z() << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w()
              << "\n";
  tum_log_->flush();
}

}  // namespace bievr
