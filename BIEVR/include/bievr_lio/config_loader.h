#ifndef BIEVR_LIO_CONFIG_LOADER_H_
#define BIEVR_LIO_CONFIG_LOADER_H_

// Clean, hierarchical YAML configuration loader with per-leaf layering across
// {params.yaml, sensor_config.yaml}. Zero silent parameter overrides.

#include <bievr_lio/common.h>
#include <bievr_lio/log++.h>
#include <bievr_lio/pipeline.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <ostream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace bievr {

struct TopicConfig {
  std::string pointcloud_topic = "/points";
  std::string imu_topic = "/imu";
  std::string bag_path;
};

struct Config {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  TopicConfig topic_config;
  Pipeline::Config pipeline_config;
  int max_num_threads = 0;  // 0 = automatic TBB concurrency
};

namespace config_internal {

// Layered read-only view over YAML documents. Supports arbitrary nested key paths
// so sensor configs cleanly override any leaf without duplicating parent sections.
class MergedYaml {
 public:
  void add(const YAML::Node& node) { nodes_.push_back(node); }

  template <typename T>
  T get(std::initializer_list<const char*> path, const T& default_value) const {
    for (auto it = nodes_.rbegin(); it != nodes_.rend(); ++it) {
      YAML::Node cur = YAML::Clone(*it);
      bool found = true;
      for (const char* key : path) {
        if (!cur || !cur.IsMap() || !cur[key]) {
          found = false;
          break;
        }
        cur = cur[key];
      }
      if (found && !cur.IsNull()) {
        return cur.as<T>();
      }
    }
    return default_value;
  }

 private:
  std::vector<YAML::Node> nodes_;
};

inline std::string joinPath(std::initializer_list<const char*> path) {
  std::ostringstream os;
  bool first = true;
  for (const char* k : path) {
    if (!first) os << '.';
    os << k;
    first = false;
  }
  return os.str();
}

template <typename T>
bool getPositive(const MergedYaml& yaml, std::initializer_list<const char*> path,
                 const T& default_value, T& out) {
  out = yaml.get<T>(path, default_value);
  if (!(out > T(0))) {
    LOG(E, "Config error: '" << joinPath(path) << "' must be positive, got " << out << ".");
    return false;
  }
  return true;
}

inline bool extrinsicFromVectors(const std::vector<double>& t_vec, const std::vector<double>& R_vec,
                                 const std::string& label, Transform& out) {
  if (t_vec.size() != 3) {
    LOG(E, "Config error: " << label << " translation must have 3 elements, got " << t_vec.size());
    return false;
  }
  if (R_vec.size() != 9) {
    LOG(E, "Config error: " << label << " rotation must have 9 elements, got " << R_vec.size());
    return false;
  }
  const V3 t(t_vec[0], t_vec[1], t_vec[2]);
  Rotation R;
  R << R_vec[0], R_vec[1], R_vec[2], R_vec[3], R_vec[4], R_vec[5], R_vec[6], R_vec[7], R_vec[8];
  out = Transform(R, t);
  return true;
}

inline void printConfigOverview(const Config& config) {
  const auto& tc = config.topic_config;
  const auto& pc = config.pipeline_config;
  auto yn = [](bool b) { return b ? "true" : "false"; };

  std::ostringstream os;
  os << "====================== AA-LIO config ======================\n";
  os << "topics:        pc=" << tc.pointcloud_topic << "  imu=" << tc.imu_topic << "\n";
  os << "threads:       "
     << (config.max_num_threads > 0 ? std::to_string(config.max_num_threads) : "auto") << "\n";
  os << "lidar:         range=[" << pc.preprocess.min_range << ", " << pc.preprocess.max_range
     << "] m  reflectivity_scale=" << pc.reflectivity_scale << "\n";
  os << "preprocess:    downsample=" << pc.preprocess.downsample_resolution
     << " m  informed=" << yn(pc.preprocess.informed_sampling) << "\n";
  os << "map:           voxel=" << pc.map.voxel_size << " m  pixel=" << pc.map.px_size
     << " m  local_cube=" << yn(pc.map.local_cube_enabled) << " (" << pc.map.local_cube_size_m
     << "m / margin " << pc.map.local_cube_trigger_margin_m << "m)\n";
  os << "intensity:     enabled=" << yn(pc.intensity.enabled)
     << "  photo_scale=" << pc.registration.photo_scale << "\n";
  os << "imu:           t_init=" << pc.imu.t_init
     << " s  zero_initial_bias=" << yn(pc.imu.zero_initial_bias)
     << "  normalized=" << pc.imu.normalized << "\n";
  os << "backend:       type=" << pc.backend_type;
  if (pc.backend_type == "liorf") {
    const auto& lb = pc.liorf_backend;
    os << "  reset=" << lb.reset_interval << "  tight=" << yn(lb.tight_coupling);
    if (lb.tight_coupling) {
      os << "(frame_sigma=" << lb.tight_frame_sigma_m << "m, init_frames=" << lb.tight_init_frames
         << ", grav_pres=" << yn(lb.gravity_preserving) << ")";
    } else {
      os << "  lidar_cov=(surface=" << lb.lidar_surface_sigma_m << "m, bearing="
         << lb.lidar_bearing_sigma_deg << "deg)";
    }
    os << "  prior_bias=(" << lb.prior_acc_bias_sigma << ","
       << lb.prior_gyro_bias_sigma << "," << lb.prior_gyro_z_bias_sigma << ")"
       << "  fail_detect=" << yn(lb.failure_detection_enabled) << "\n";
  } else {
    os << "  window_s=" << pc.ceres_backend.window_s << "\n";
  }
  os << "tunnel:        enabled=" << yn(pc.tunnel.enabled)
     << "  switch=" << pc.tunnel.switcher.mode
     << "  axis_frame=" << pc.tunnel.axis.frame
     << "  axis_range=+/-" << pc.tunnel.axis.max_x_m << "m"
     << "  slope_plane=" << yn(pc.tunnel.axis.fit_on_slope_plane)
     << "  semantic=" << yn(pc.tunnel.semantic.enabled)
     << "  curved_proj=" << yn(pc.tunnel.semantic.curved_projection)
     << "(s<=" << pc.tunnel.semantic.max_axial_range_m << "m)"
     << "  reg_mode=" << pc.tunnel.registration_mode
     << "  axial_thresh_deg=" << pc.tunnel.axial_angle_threshold_deg
     << "  min_axial=" << pc.tunnel.min_axial_points
     << "  max_axial_w=" << pc.tunnel.max_axial_weight << "\n";
  os << "==========================================================";
  LOG(I, os.str());
}

}  // namespace config_internal

inline bool loadConfigFromYaml(const std::vector<std::string>& yaml_paths, Config& config) {
  config_internal::MergedYaml yaml;
  for (const std::string& path : yaml_paths) {
    if (path.empty()) continue;
    LOG(I, "Loading config from '" << path << "'.");
    try {
      yaml.add(YAML::LoadFile(path));
    } catch (const std::exception& e) {
      LOG(E, "Failed to load YAML config '" << path << "': " << e.what());
      return false;
    }
  }

  auto& tc = config.topic_config;
  auto& pc = config.pipeline_config;

  // --- topics & lidar (typically sensor_config) ---
  tc.pointcloud_topic = yaml.get<std::string>({"topics", "pointcloud"}, tc.pointcloud_topic);
  tc.imu_topic = yaml.get<std::string>({"topics", "imu"}, tc.imu_topic);
  pc.preprocess.min_range = yaml.get<double>({"lidar", "min_range_m"}, 0.5);
  pc.preprocess.max_range = yaml.get<double>({"lidar", "max_range_m"}, 100.0);
  if (!config_internal::getPositive(yaml, {"lidar", "reflectivity_scale"}, 1.0,
                                    pc.reflectivity_scale)) {
    return false;
  }

  // --- preprocess ---
  if (!config_internal::getPositive(yaml, {"preprocess", "downsample_resolution_m"}, 0.1,
                                    pc.preprocess.downsample_resolution)) {
    return false;
  }
  pc.preprocess.informed_sampling = yaml.get<bool>({"preprocess", "informed_sampling"}, true);

  // --- map ---
  int max_size = 0;
  if (!config_internal::getPositive(yaml, {"map", "pixel_size_m"}, 0.05, pc.map.px_size) ||
      !config_internal::getPositive(yaml, {"map", "voxel_size_m"}, 0.5, pc.map.voxel_size) ||
      !config_internal::getPositive(yaml, {"map", "normal_tolerance_deg"}, 3.0,
                                    pc.map.norm_tol_deg) ||
      !config_internal::getPositive(yaml, {"map", "max_size"}, 1500000, max_size)) {
    return false;
  }
  pc.map.max_size = static_cast<size_t>(max_size);
  pc.map.smooth = yaml.get<bool>({"map", "smooth"}, true);
  pc.map.weighted = yaml.get<bool>({"map", "weighted"}, true);
  pc.map_frame = yaml.get<std::string>({"map", "frame"}, "odom");

  pc.map.local_cube_enabled = yaml.get<bool>({"map", "local_cube", "enabled"}, true);
  if (!config_internal::getPositive(yaml, {"map", "local_cube", "size_m"}, 400.0,
                                    pc.map.local_cube_size_m) ||
      !config_internal::getPositive(yaml, {"map", "local_cube", "trigger_margin_m"}, 150.0,
                                    pc.map.local_cube_trigger_margin_m)) {
    return false;
  }
  if (pc.map.local_cube_enabled &&
      pc.map.local_cube_size_m <= 2.0 * (pc.map.local_cube_trigger_margin_m + 10.0)) {
    LOG(E, "map.local_cube.size_m must exceed 2 * (trigger_margin_m + 10.0).");
    return false;
  }

  // --- intensity ---
  auto& ic = pc.intensity;
  ic.enabled = yaml.get<bool>({"intensity", "enabled"}, true);
  int num_voxels = 0;
  const std::vector<int> window = yaml.get<std::vector<int>>({"intensity", "window"}, {41, 7});
  if (!config_internal::getPositive(yaml, {"intensity", "image_width"}, 1024, ic.image_width) ||
      !config_internal::getPositive(yaml, {"intensity", "image_height"}, 128, ic.image_height) ||
      !config_internal::getPositive(yaml, {"intensity", "scale"}, 1.0, ic.scale) ||
      !config_internal::getPositive(yaml, {"intensity", "brightness_scale"}, 140.0,
                                    ic.brightness_scale) ||
      !config_internal::getPositive(yaml, {"intensity", "max_range_m"}, 30.0, ic.max_range) ||
      !config_internal::getPositive(yaml, {"intensity", "num_voxels"}, 100, num_voxels) ||
      !config_internal::getPositive(yaml, {"intensity", "degeneracy_ratio"}, 10.0,
                                    ic.degeneracy_ratio) ||
      !config_internal::getPositive(yaml, {"intensity", "photo_scale"}, 0.002,
                                    pc.registration.photo_scale)) {
    return false;
  }
  ic.num_voxels = static_cast<size_t>(num_voxels);
  ic.min_range = yaml.get<double>({"intensity", "min_range_m"}, 0.0);
  ic.fov_up_deg = yaml.get<double>({"intensity", "fov_up_deg"}, 45.0);
  ic.fov_down_deg = yaml.get<double>({"intensity", "fov_down_deg"}, -45.0);
  ic.pixel_shift_by_row = yaml.get<std::vector<int>>({"intensity", "pixel_shift_by_row"}, {});
  ic.line_highpass = yaml.get<std::vector<double>>({"intensity", "line_highpass"}, {});
  ic.line_lowpass = yaml.get<std::vector<double>>({"intensity", "line_lowpass"}, {});
  pc.map.smooth_intensity = yaml.get<bool>({"intensity", "smooth"}, true);
  if (window.size() != 2 || window[0] <= 0 || window[1] <= 0 || ic.fov_up_deg <= ic.fov_down_deg) {
    LOG(E, "Invalid intensity window or FOV configuration.");
    return false;
  }
  ic.window_width = window[0];
  ic.window_height = window[1];

  // --- registration ---
  if (!config_internal::getPositive(yaml, {"registration", "huber_delta"}, 0.1,
                                    pc.registration.huber_delta) ||
      !config_internal::getPositive(yaml, {"registration", "max_iterations"}, 20,
                                    pc.registration.max_iterations)) {
    return false;
  }

  // --- imu ---
  pc.body_frame = yaml.get<std::string>({"imu", "frame"}, "imu");
  if (!config_internal::getPositive(yaml, {"imu", "t_init_s"}, 0.2, pc.imu.t_init)) return false;
  pc.imu.zero_initial_bias = yaml.get<bool>({"imu", "zero_initial_bias"}, true);
  pc.imu.normalized = yaml.get<double>({"imu", "normalized"}, -1.0);

  // IMU noise (shared by LiorfBackend, overridable per sensor)
  auto& lb = pc.liorf_backend;
  if (!config_internal::getPositive(yaml, {"imu", "noise", "acc_noise"}, 3.9939570888238808e-3,
                                    lb.acc_noise) ||
      !config_internal::getPositive(yaml, {"imu", "noise", "gyro_noise"}, 1.5636343949698187e-3,
                                    lb.gyro_noise) ||
      !config_internal::getPositive(yaml, {"imu", "noise", "acc_bias_walk"}, 6.4356659353532566e-5,
                                    lb.acc_bias_walk) ||
      !config_internal::getPositive(yaml, {"imu", "noise", "gyro_bias_walk"}, 3.5640318696367613e-5,
                                    lb.gyro_bias_walk)) {
    return false;
  }

  // --- backend ---
  pc.backend_type = yaml.get<std::string>({"backend", "type"}, "liorf");
  if (pc.backend_type != "liorf" && pc.backend_type != "ceres") {
    LOG(E, "backend.type must be 'liorf' or 'ceres', got '" << pc.backend_type << "'.");
    return false;
  }
  int reset_interval = 100;
  const double legacy_prior_bias =
      yaml.get<double>({"backend", "liorf", "prior_bias_sigma"}, -1.0);
  const double default_acc_bias_sigma = legacy_prior_bias > 0.0 ? legacy_prior_bias : 0.001;
  const double default_gyro_bias_sigma = legacy_prior_bias > 0.0 ? legacy_prior_bias : 0.001;
  const double default_gyro_z_bias_sigma = legacy_prior_bias > 0.0 ? legacy_prior_bias : 0.02;
  if (!config_internal::getPositive(yaml, {"backend", "liorf", "reset_interval"}, 100,
                                    reset_interval) ||
      !config_internal::getPositive(yaml, {"backend", "liorf", "prior_pose_sigma"}, 0.01,
                                    lb.prior_pose_sigma) ||
      !config_internal::getPositive(yaml, {"backend", "liorf", "prior_velocity_sigma"}, 10000.0,
                                    lb.prior_velocity_sigma) ||
      !config_internal::getPositive(yaml, {"backend", "liorf", "prior_acc_bias_sigma"},
                                    default_acc_bias_sigma, lb.prior_acc_bias_sigma) ||
      !config_internal::getPositive(yaml, {"backend", "liorf", "prior_gyro_bias_sigma"},
                                    default_gyro_bias_sigma, lb.prior_gyro_bias_sigma) ||
      !config_internal::getPositive(yaml, {"backend", "liorf", "prior_gyro_z_bias_sigma"},
                                    default_gyro_z_bias_sigma, lb.prior_gyro_z_bias_sigma) ||
      !config_internal::getPositive(yaml,
                                    {"backend", "liorf", "lidar_covariance", "surface_sigma_m"},
                                    0.7, lb.lidar_surface_sigma_m) ||
      !config_internal::getPositive(yaml,
                                    {"backend", "liorf", "failure_detection", "max_velocity_m_s"},
                                    30.0, lb.max_velocity_m_s) ||
      !config_internal::getPositive(yaml, {"backend", "liorf", "failure_detection", "max_acc_bias"},
                                    1.0, lb.max_acc_bias) ||
      !config_internal::getPositive(yaml,
                                    {"backend", "liorf", "failure_detection", "max_gyro_bias"}, 1.0,
                                    lb.max_gyro_bias) ||
      !config_internal::getPositive(yaml, {"backend", "ceres", "window_s"}, 10.0,
                                    pc.ceres_backend.window_s)) {
    return false;
  }
  lb.lidar_bearing_sigma_deg =
      yaml.get<double>({"backend", "liorf", "lidar_covariance", "bearing_sigma_deg"}, 1.0);
  if (!std::isfinite(lb.lidar_bearing_sigma_deg) || lb.lidar_bearing_sigma_deg < 0.0 ||
      lb.lidar_bearing_sigma_deg >= 90.0) {
    LOG(E, "Config error: backend.liorf.lidar_covariance.bearing_sigma_deg must be in [0, 90).");
    return false;
  }
  lb.reset_interval = static_cast<unsigned>(reset_interval);
  lb.tight_coupling = yaml.get<bool>({"backend", "liorf", "tight_coupling"}, false);
  lb.gravity_preserving = yaml.get<bool>({"backend", "liorf", "gravity_preserving"}, true);
  int tight_init_frames = 1;
  if (!config_internal::getPositive(yaml, {"backend", "liorf", "tight_frame_sigma_m"}, 0.05,
                                    lb.tight_frame_sigma_m) ||
      !config_internal::getPositive(yaml, {"backend", "liorf", "tight_init_frames"}, 1,
                                    tight_init_frames)) {
    return false;
  }
  lb.tight_init_frames = static_cast<unsigned>(tight_init_frames);
  lb.failure_detection_enabled =
      yaml.get<bool>({"backend", "liorf", "failure_detection", "enabled"}, false);
  pc.imu.window_length_s = pc.ceres_backend.window_s;

  // --- tunnel ---
  auto resolveModelPath = [&](const std::string& raw) -> std::string {
    if (raw.empty()) return raw;
    namespace fs = std::filesystem;
    fs::path mp(raw);
    if (mp.is_absolute()) return raw;
    std::error_code ec;
    if (fs::exists(mp, ec)) return fs::weakly_canonical(mp, ec).string();
    for (const std::string& yp : yaml_paths) {
      if (yp.empty()) continue;
      fs::path cand = fs::path(yp).parent_path() / mp;
      if (fs::exists(cand, ec)) return fs::weakly_canonical(cand, ec).string();
    }
    return raw;
  };
  auto& tun = pc.tunnel;
  tun.enabled = yaml.get<bool>({"tunnel", "enabled"}, true);
  tun.switcher.mode = yaml.get<std::string>({"tunnel", "switch", "mode"}, "classifier");
  tun.switcher.model_path = resolveModelPath(
      yaml.get<std::string>({"tunnel", "switch", "classifier", "model_path"}, ""));
  tun.switcher.enter_probability =
      yaml.get<double>({"tunnel", "switch", "classifier", "enter_probability"}, 0.7);
  tun.switcher.exit_probability =
      yaml.get<double>({"tunnel", "switch", "classifier", "exit_probability"}, 0.3);
  tun.switcher.confirmation_frames =
      yaml.get<int>({"tunnel", "switch", "classifier", "confirmation_frames"}, 3);

  if (tun.switcher.mode != "classifier" && tun.switcher.mode != "profile") {
    LOG(E, "tunnel.switch.mode must be 'classifier' or 'profile'.");
    return false;
  }
  if (tun.switcher.confirmation_frames < 1 ||
      !(tun.switcher.exit_probability >= 0.0 &&
        tun.switcher.exit_probability < tun.switcher.enter_probability &&
        tun.switcher.enter_probability <= 1.0)) {
    LOG(E, "Invalid tunnel.switch.classifier thresholds.");
    return false;
  }
  if (tun.enabled && tun.switcher.mode == "classifier" && tun.switcher.model_path.empty()) {
    LOG(E, "tunnel.switch.classifier.model_path is required in classifier mode.");
    return false;
  }

  tun.axis.frame = yaml.get<std::string>({"tunnel", "axis", "frame"}, "lidar");
  tun.axis.fit_on_slope_plane = yaml.get<bool>({"tunnel", "axis", "fit_on_slope_plane"}, true);
  if (!config_internal::getPositive(yaml, {"tunnel", "axis", "cylindrical_axial_spacing_m"}, 1.0,
                                    tun.axis.cylindrical_axial_spacing_m) ||
      !config_internal::getPositive(yaml, {"tunnel", "axis", "cylindrical_angular_spacing_deg"},
                                    1.0, tun.axis.cylindrical_angular_spacing_deg)) {
    return false;
  }
  // Use the active sensor's LiDAR maximum range for the symmetric axial window.
  tun.axis.min_x_m = -pc.preprocess.max_range;
  tun.axis.max_x_m = pc.preprocess.max_range;
  if ((tun.axis.frame != "lidar" && tun.axis.frame != "vehicle") ||
      tun.axis.cylindrical_angular_spacing_deg > 360.0 ||
      std::abs(360.0 / tun.axis.cylindrical_angular_spacing_deg -
               std::round(360.0 / tun.axis.cylindrical_angular_spacing_deg)) > 1e-8) {
    LOG(E, "Invalid tunnel.axis configuration.");
    return false;
  }

  tun.semantic.enabled = yaml.get<bool>({"tunnel", "semantic", "enabled"}, true);
  tun.semantic.model_path =
      resolveModelPath(yaml.get<std::string>({"tunnel", "semantic", "model_path"}, ""));
  tun.semantic.filter_dilation_cells =
      yaml.get<int>({"tunnel", "semantic", "filter_dilation_cells"}, 0);
  tun.semantic.curved_projection =
      yaml.get<bool>({"tunnel", "semantic", "curved_projection"}, true);
  tun.semantic.max_axial_range_m = pc.preprocess.max_range;
  tun.semantic.max_curvature_inv_m =
      yaml.get<double>({"tunnel", "semantic", "max_curvature_inv_m"}, 0.02);
  if (tun.semantic.filter_dilation_cells < 0 || tun.semantic.filter_dilation_cells > 128) {
    LOG(E, "tunnel.semantic.filter_dilation_cells must be in [0, 128].");
    return false;
  }
  if (!std::isfinite(tun.semantic.max_axial_range_m) || tun.semantic.max_axial_range_m < 0.0 ||
      !std::isfinite(tun.semantic.max_curvature_inv_m) || tun.semantic.max_curvature_inv_m <= 0.0) {
    LOG(E, "Invalid tunnel.semantic curved_projection parameters.");
    return false;
  }
  if (tun.enabled && tun.semantic.enabled && tun.semantic.model_path.empty()) {
    LOG(E, "tunnel.semantic.model_path is required when tunnel.semantic.enabled is true.");
    return false;
  }

  tun.registration_mode = yaml.get<int>({"tunnel", "registration", "mode"}, 2);
  if (tun.registration_mode < 0 || tun.registration_mode > 2) {
    LOG(E, "tunnel.registration.mode must be 0, 1, or 2.");
    return false;
  }
  tun.axial_angle_threshold_deg =
      yaml.get<double>({"tunnel", "registration", "axial_angle_threshold_deg"}, 60.0);
  if (!std::isfinite(tun.axial_angle_threshold_deg) || tun.axial_angle_threshold_deg <= 0.0 ||
      tun.axial_angle_threshold_deg > 90.0) {
    LOG(E, "tunnel.registration.axial_angle_threshold_deg must be in (0, 90].");
    return false;
  }
  tun.min_axial_points = yaml.get<int>({"tunnel", "registration", "min_axial_points"}, 20);
  tun.max_axial_weight = yaml.get<double>({"tunnel", "registration", "max_axial_weight"}, 10.0);
  if (tun.min_axial_points < 1 || !std::isfinite(tun.max_axial_weight) ||
      tun.max_axial_weight < 1.0) {
    LOG(E, "tunnel.registration.min_axial_points >= 1 and max_axial_weight >= 1.0 required.");
    return false;
  }

  // --- debug ---
  pc.print_debug = yaml.get<bool>({"debug", "log"}, false);
  pc.print_dashboard = yaml.get<bool>({"debug", "dashboard"}, true);
  pc.dashboard_ascii_path = yaml.get<std::string>({"debug", "dashboard_ascii_path"}, "");
  pc.print_timing = yaml.get<bool>({"debug", "timing"}, false);
  pc.stage_timing_csv = yaml.get<bool>({"debug", "stage_timing_csv"}, true);
  pc.publish_all_clouds = yaml.get<bool>({"debug", "publish_all_clouds"}, false);
  pc.publish_tunnel_viz = yaml.get<bool>({"debug", "publish_tunnel_viz"}, true);
  pc.log_path = yaml.get<std::string>({"debug", "trajectory_path"}, "");
  pc.map_path = yaml.get<std::string>({"debug", "map_path"}, "");

  if (pc.print_dashboard && pc.dashboard_ascii_path.empty()) {
    namespace fs = std::filesystem;
    for (const std::string& p : yaml_paths) {
      if (p.empty()) continue;
      const fs::path dir = fs::path(p).parent_path();
      for (const fs::path& cand_dir : {dir, dir.parent_path()}) {
        const fs::path cand = cand_dir / "bievr_ascii.txt";
        std::error_code ec;
        if (fs::exists(cand, ec)) {
          pc.dashboard_ascii_path = cand.string();
          break;
        }
      }
      if (!pc.dashboard_ascii_path.empty()) break;
    }
  }

  LOG_SET_LEVEL(pc.print_debug ? BaseSeverity::DEBUG : BaseSeverity::INFO);

  // --- calibration ---
  if (!config_internal::extrinsicFromVectors(
          yaml.get<std::vector<double>>({"calibration", "translation"}, {}),
          yaml.get<std::vector<double>>({"calibration", "rotation"}, {}), "calibration",
          pc.T_I_L)) {
    return false;
  }

  // --- concurrency ---
  config.max_num_threads = yaml.get<int>({"max_num_threads"}, 0);
  if (config.max_num_threads < 0) {
    LOG(E, "max_num_threads must be >= 0.");
    return false;
  }

  config_internal::printConfigOverview(config);
  return true;
}

inline bool loadConfigFromArgs(const std::vector<std::string>& args, Config& config) {
  std::string sensor_config_file;
  std::string params_file;
  std::string bag_path;
  bool have_bag = false;

  for (size_t i = 1; i < args.size(); ++i) {
    auto value = [&](const char* flag) -> std::string {
      if (i + 1 >= args.size()) {
        LOG(E, "Missing value after " << flag << ".");
        return "";
      }
      return args[++i];
    };
    if (args[i] == "--sensor_config_file") {
      sensor_config_file = value("--sensor_config_file");
    } else if (args[i] == "--params_file") {
      params_file = value("--params_file");
    } else if (args[i] == "--bag") {
      bag_path = value("--bag");
      have_bag = true;
    } else {
      LOG(W, "Ignoring unrecognized argument '" << args[i] << "'.");
    }
  }

  if (!loadConfigFromYaml({params_file, sensor_config_file}, config)) {
    return false;
  }
  if (have_bag) {
    config.topic_config.bag_path = bag_path;
  }
  return true;
}

}  // namespace bievr

#endif  // BIEVR_LIO_CONFIG_LOADER_H_
