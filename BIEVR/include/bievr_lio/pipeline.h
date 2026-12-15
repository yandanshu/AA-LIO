#ifndef BIEVR_LIO_PIPELINE_H_
#define BIEVR_LIO_PIPELINE_H_

#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <typeindex>
#include <unordered_map>
#include <vector>

#include "bievr_lio/bievr_map.h"
#include "bievr_lio/ceres_backend.h"
#include "bievr_lio/common.h"
#include "bievr_lio/imu_integrator.h"
#include "bievr_lio/inertial_backend.h"
#include "bievr_lio/intensity.h"
#include "bievr_lio/liorf_backend.h"
#include "bievr_lio/log++.h"
#include "bievr_lio/ls_optimizer.h"
#include "bievr_lio/preprocess.h"
#include "bievr_lio/tunnel/axis_estimator.h"
#include "bievr_lio/tunnel/cross_section_grid.h"
#include "bievr_lio/tunnel/semantic_filter.h"
#include "bievr_lio/tunnel/tunnel_switch.h"
#include "bievr_lio/utils.h"

namespace bievr {

class Pipeline {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  struct TunnelConfig {
    bool enabled = true;
    tunnel::TunnelSwitch::Config switcher;
    tunnel::AxisEstimatorConfig axis;
    tunnel::SemanticFilterConfig semantic;
    int registration_mode = 2;  // 0: baseline | 1: grouped | 2: grouped projected tangent-plane
    double axial_angle_threshold_deg = 60.0;
    int min_axial_points = 20;
    double max_axial_weight = 10.0;
  };

  struct Config {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    PreprocessConfig preprocess;
    double reflectivity_scale = 1.0;  // Sensor raw intensity -> [0, 255] scale
    BIEVRMap::Config map;
    IntensityConfig intensity;
    RegistrationConfig registration;
    ImuConfig imu;

    std::string backend_type = "liorf";  // "liorf" | "ceres"
    LiorfBackend::Config liorf_backend;
    CeresWindowBackend::Config ceres_backend;

    TunnelConfig tunnel;

    Transform T_I_L = Transform::Identity();
    std::string map_frame = "odom";
    std::string body_frame = "imu";

    bool print_debug = false;
    bool print_dashboard = true;
    std::string dashboard_ascii_path;
    bool print_timing = false;
    bool stage_timing_csv = true;
    bool publish_all_clouds = false;
    bool publish_tunnel_viz = true;
    std::string log_path;
    std::string map_path;

    size_t min_points_for_map_init = 100;
    size_t map_size_running_threshold = 5;
    size_t informed_sample_count = 300;
  };

  // Read-only per-frame snapshot exposed to external observers (e.g. decoupled sample exporter).
  struct FrameObservation {
    uint64_t stamp_ns = 0;
    uint32_t seq = 0;
    double elapsed_s = 0.0;
    bool tunnel_active = false;
    double profile_interval_start_s = std::numeric_limits<double>::quiet_NaN();
    const tunnel::CrossSectionGrid* cross_section_grid = nullptr;
  };

  using FrameObserver = std::function<void(const FrameObservation&)>;

  explicit Pipeline(const Config& config);
  virtual ~Pipeline() = default;

  void processFrame(const std::vector<ImuMeasurement>& imu_data,
                    const StampedIntensityPointcloud& points_L);

  bool saveMap() const;

  void registerPointcloudSubscriberCheck(std::function<bool(const std::string&)> check) {
    pointcloud_has_subscribers_ = std::move(check);
  }
  void registerMarkerSubscriberCheck(std::function<bool(const std::string&)> check) {
    marker_has_subscribers_ = std::move(check);
  }
  void registerPathSubscriberCheck(std::function<bool(const std::string&)> check) {
    path_has_subscribers_ = std::move(check);
  }
  void registerImageSubscriberCheck(std::function<bool(const std::string&)> check) {
    image_has_subscribers_ = std::move(check);
  }

  void registerFrameObserver(FrameObserver observer) { frame_observer_ = std::move(observer); }
  void setForceCrossSectionGrid(bool force) { force_cross_section_grid_ = force; }
  void setSkipSemanticInference(bool skip) { skip_semantic_inference_ = skip; }

  template <typename T>
  void registerPublisher(std::function<void(const T&, const Header&, const std::string& topic,
                                            const std::string& child_frame)>
                             func) {
    publishers_[typeid(T)] = [func](const void* val, const Header& header,
                                    const std::string& topic, const std::string& child_frame) {
      func(*static_cast<const T*>(val), header, topic, child_frame);
    };
  }

 private:
  enum class Phase { NeedBias, NeedMap, Running };

  struct SourceSamples {
    Pointcloud filtered;
    Pointcloud coarse;
    Pointcloud fine;
    Pointcloud intensity;
    std::vector<double> filtered_intensities;
    std::vector<double> intensity_values;
    IntensitySamplingInfo intensity_info;
  };

  bool initializeBias(const std::vector<ImuMeasurement>& imu_data, const Pointcloud& points_I,
                      const IntensityView& intensities);
  void tryInitMap(uint64_t stamp, const State& x_pred, const Transform& T_W_I_init,
                  const Pointcloud& undistorted_I, const IntensityView& intensities,
                  const Header& header);
  void sampleSource(const Pointcloud& undistorted_I, const IntensityView& intensities,
                    const Transform& T_W_I_init, SourceSamples& samples) const;
  void recordState(uint64_t stamp, const Quaternion& quat, const V3& p, const V3& v);

  template <typename T>
  void publish(const T& value, const Header& header, const std::string& topic,
               const std::string& child_frame = "") const {
    auto it = publishers_.find(typeid(T));
    if (it != publishers_.end()) {
      it->second(static_cast<const void*>(&value), header, topic, child_frame);
    }
  }

  bool hasSubscribers(const char* topic) const {
    return !pointcloud_has_subscribers_ || pointcloud_has_subscribers_(topic);
  }
  bool hasMarkerSubscribers(const char* topic) const {
    return marker_has_subscribers_ && marker_has_subscribers_(topic);
  }
  bool hasPathSubscribers(const char* topic) const {
    return path_has_subscribers_ && path_has_subscribers_(topic);
  }
  bool hasImageSubscribers(const char* topic) const {
    return image_has_subscribers_ && image_has_subscribers_(topic);
  }
  bool anySubscribers(std::initializer_list<const char*> topics) const;

  void publishTunnelVisualizations(const Header& header, const Transform& T_W_I,
                                   const Transform& T_W_I_init, const V3& velocity_W,
                                   const SourceSamples& samples,
                                   const Pointcloud& full_scan_points_I, bool tunnel_active,
                                   bool tunnel_changed, const tunnel::AxisEstimate& axis,
                                   const std::optional<tunnel::SectionBasis>& local_axis_frame,
                                   const LsqRegistration& optimizer);
  void publishFrame(const Header& header, const Transform& T_W_I, const Pointcloud& registered,
                    const SourceSamples& samples, const Pointcloud& undistorted_I,
                    const IntensityView& intensities);
  void publishLatestState(const Header& header);
  void publishDebugClouds(const SourceSamples& samples, const Pointcloud& undistorted_I,
                          const IntensityView& intensities, const Transform& T_W_I,
                          const Header& header);
  IntensityPointcloud intensityVoxelCloud(const std::vector<size_t>& voxel_hashes) const;
  void logTUM(double timestamp_s, const Transform& pose);

  Config config_;
  Phase phase_ = Phase::NeedBias;
  size_t seq_counter_ = 0;
  std::map<uint64_t, State> recent_states_;  // Recent 10s trajectory for slope-plane & latest state
  TrajectoryPath trajectory_;

  std::unique_ptr<BiasInitializer> bias_initializer_;
  std::unique_ptr<IntensityProcessor> intensity_processor_;
  std::shared_ptr<BIEVRMap> map_;
  std::unique_ptr<InertialBackend> backend_;

  std::unique_ptr<tunnel::TunnelSwitch> tunnel_switch_;
  std::unique_ptr<tunnel::AxisEstimator> axis_estimator_;
  std::unique_ptr<tunnel::SemanticFilter> semantic_filter_;

  V3 acc_bias_ = V3::Zero();
  V3 gyro_bias_ = V3::Zero();
  V3 gravity_dir_ = V3(0.0, 0.0, 1.0);
  V3 latest_gyro_ = V3::Zero();
  double imu_acc_scale_ = 1.0;
  double axis_arrow_sign_ = 1.0;

  bool force_cross_section_grid_ = false;
  bool skip_semantic_inference_ = false;
  FrameObserver frame_observer_;

  using PublishFn =
      std::function<void(const void*, const Header&, const std::string&, const std::string&)>;
  std::unordered_map<std::type_index, PublishFn> publishers_;
  std::function<bool(const std::string&)> pointcloud_has_subscribers_;
  std::function<bool(const std::string&)> marker_has_subscribers_;
  std::function<bool(const std::string&)> path_has_subscribers_;
  std::function<bool(const std::string&)> image_has_subscribers_;

  std::shared_ptr<std::ofstream> tum_log_;
  std::shared_ptr<std::ofstream> timing_csv_;
  DashboardState dashboard_;
};

}  // namespace bievr

#endif  // BIEVR_LIO_PIPELINE_H_
