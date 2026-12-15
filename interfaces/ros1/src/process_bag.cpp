#include <bievr_lio/common.h>
#include <bievr_lio/config_loader.h>
#include <bievr_lio/log++.h>
#include <bievr_lio/synchronizer.h>
#include <bievr_lio/timing.h>
#include <bievr_lio/tunnel/manual_profile.h>
#include <fcntl.h>
#include <poll.h>
#include <ros/ros.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <sensor_msgs/CompressedImage.h>
#include <sensor_msgs/Image.h>
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#include <termios.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "bievr_lio_ros/publisher.h"
#include "bievr_lio_ros/sample_exporter.h"
#include "bievr_ros_common/conversions.h"
#ifdef BIEVR_WITH_LIVOX
#include <livox_ros_driver/CustomMsg.h>
#endif
#ifdef BIEVR_WITH_LIVOX2
#include <livox_ros_driver2/CustomMsg.h>
#endif

namespace {

class TerminalKeyboardPause {
 public:
  explicit TerminalKeyboardPause(bool enabled) {
    if (!enabled) return;

    fd_ = open("/dev/tty", O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0 || !isatty(fd_)) {
      if (fd_ >= 0) close(fd_);
      fd_ = -1;

      // roslaunch starts nodes in a new session, where /dev/tty may not exist.
      // Walk ancestors to reuse the launch process's terminal stdin instead.
      pid_t pid = getppid();
      for (int depth = 0; depth < 32 && pid > 1 && fd_ < 0; ++depth) {
        const std::string fd_path = "/proc/" + std::to_string(pid) + "/fd/0";
        fd_ = open(fd_path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
        if (fd_ >= 0 && !isatty(fd_)) {
          close(fd_);
          fd_ = -1;
        }

        const std::string stat_path = "/proc/" + std::to_string(pid) + "/stat";
        FILE* stat = std::fopen(stat_path.c_str(), "r");
        if (!stat) break;
        char buffer[4096]{};
        const bool read_ok = std::fgets(buffer, sizeof(buffer), stat) != nullptr;
        std::fclose(stat);
        if (!read_ok) break;
        const char* close_paren = std::strrchr(buffer, ')');
        int parent = 0;
        if (!close_paren || std::sscanf(close_paren + 1, " %*c %d", &parent) != 1) break;
        pid = parent;
      }
    }

    if (fd_ < 0) {
      ROS_WARN("Keyboard pause enabled, but no launch terminal was found.");
      return;
    }
    if (tcgetattr(fd_, &original_) != 0) {
      close(fd_);
      fd_ = -1;
      ROS_WARN("Keyboard pause enabled, but terminal settings could not be read.");
      return;
    }
    termios raw = original_;
    raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
    if (tcsetattr(fd_, TCSANOW, &raw) != 0) {
      close(fd_);
      fd_ = -1;
      ROS_WARN("Keyboard pause enabled, but terminal raw mode could not be set.");
      return;
    }

    ROS_INFO("SPACE in the launch terminal toggles bag pause/resume (no Enter needed).");
    input_thread_ = std::thread(&TerminalKeyboardPause::readKeys, this);
  }

  ~TerminalKeyboardPause() {
    stopping_.store(true);
    condition_.notify_all();
    if (input_thread_.joinable()) input_thread_.join();
    if (fd_ >= 0) {
      tcsetattr(fd_, TCSANOW, &original_);
      close(fd_);
    }
  }

  void waitWhilePaused() {
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [&] { return !paused_.load() || stopping_.load() || !ros::ok(); });
  }

 private:
  void readKeys() {
    while (!stopping_.load() && ros::ok()) {
      pollfd event{fd_, POLLIN, 0};
      const int ready = poll(&event, 1, 100);
      if (ready <= 0 || !(event.revents & POLLIN)) continue;

      char keys[128];
      const ssize_t count = read(fd_, keys, sizeof(keys));
      for (ssize_t i = 0; i < count; ++i) {
        if (keys[i] != ' ') continue;

        bool paused;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          paused = !paused_.load();
          paused_.store(paused);
        }
        ROS_INFO("Bag %s; press SPACE to %s.", paused ? "paused" : "resumed",
                 paused ? "resume" : "pause");
        condition_.notify_all();
      }
    }
    condition_.notify_all();
  }

  int fd_ = -1;
  termios original_{};
  std::atomic<bool> paused_{false};
  std::atomic<bool> stopping_{false};
  std::mutex mutex_;
  std::condition_variable condition_;
  std::thread input_thread_;
};

}  // namespace

int main(int argc, char** argv) {
  srand(1);
  ros::init(argc, argv, "bievr_lio_bag_node");
  ros::NodeHandle nh;
  ros::NodeHandle private_nh("~");

  bool keep_alive = true;
  bool keyboard_pause_enabled = true;
  std::string image_topic;
  std::string trajectory_path;
  bool sample_export = false;
  std::string sample_output_dir;
  std::string sample_dataset;
  std::string sample_sequence;

  private_nh.param("keep_alive", keep_alive, true);
  private_nh.param("keyboard_pause", keyboard_pause_enabled, true);
  private_nh.param<std::string>("image_topic", image_topic, "");
  private_nh.param<std::string>("trajectory_path", trajectory_path, "");
  private_nh.param("sample_export", sample_export, false);
  private_nh.param<std::string>("sample_output_dir", sample_output_dir, "");
  private_nh.param<std::string>("sample_dataset", sample_dataset, "");
  private_nh.param<std::string>("sample_sequence", sample_sequence, "");

  bievr::Config config;
  if (!bievr::loadConfigFromArgs({argv, argv + argc}, config)) {
    LOG(E, "Failed to load config.");
    return -1;
  }
  if (!trajectory_path.empty()) {
    config.pipeline_config.log_path = trajectory_path;
  }

  const int n_threads =
      config.max_num_threads > 0 ? config.max_num_threads : tbb::this_task_arena::max_concurrency();
  tbb::global_control tbb_control(tbb::global_control::max_allowed_parallelism, n_threads);
  LOG(I, config.max_num_threads > 0, "TBB parallelism limited to " << n_threads << " threads.");

  rosbag::Bag bag;
  bag.open(config.topic_config.bag_path, rosbag::bagmode::Read);

  if (config.pipeline_config.tunnel.enabled &&
      config.pipeline_config.tunnel.switcher.mode == "profile") {
    rosbag::View all_messages(bag);
    auto& sw = config.pipeline_config.tunnel.switcher;
    sw.time_origin_s = all_messages.size() ? all_messages.getBeginTime().toSec() : 0.0;
    const auto path = bievr::tunnel::manualProfilePath(config.topic_config.bag_path);
    const auto sequence = bievr::tunnel::sequenceFromBag(config.topic_config.bag_path);
    try {
      sw.intervals_s = bievr::tunnel::readManualProfile(path, sequence);
    } catch (const std::exception& e) {
      LOG(E, e.what());
      return 1;
    }
    LOG(I, "Manual tunnel profile: " << path << " seq=" << sequence
                                     << " intervals=" << sw.intervals_s.size());
  }

  auto pipeline = std::make_shared<bievr::Pipeline>(config.pipeline_config);

  std::unique_ptr<bievr_ros::SampleExporter> exporter;
  if (sample_export) {
    if (sample_output_dir.empty() || sample_dataset.empty() || sample_sequence.empty()) {
      LOG(E, "sample_export requires sample_output_dir, sample_dataset, and sample_sequence.");
      return 1;
    }
    const bool rel_origin = (config.pipeline_config.tunnel.switcher.mode != "profile");
    exporter = std::make_unique<bievr_ros::SampleExporter>(sample_output_dir, sample_dataset,
                                                           sample_sequence, rel_origin);
    pipeline->setForceCrossSectionGrid(true);
    pipeline->setSkipSemanticInference(true);
    pipeline->registerFrameObserver(
        [&exporter](const bievr::Pipeline::FrameObservation& obs) { exporter->onFrame(obs); });
    LOG(I, "Decoupled sample exporter enabled -> " << sample_output_dir);
  }

  bievr::Synchronizer synchronizer(pipeline);
  bievr::Publisher lio_pub(nh, pipeline, "bievr_lio");

  std::vector<std::string> topics = {config.topic_config.pointcloud_topic,
                                     config.topic_config.imu_topic};
  ros::Publisher image_pub;
  if (!image_topic.empty()) {
    topics.push_back(image_topic);
    rosbag::View image_view(bag, rosbag::TopicQuery({image_topic}));
    if (image_view.size() > 0) {
      const auto first = *image_view.begin();
      if (first.getDataType() == "sensor_msgs/CompressedImage") {
        image_pub = nh.advertise<sensor_msgs::CompressedImage>(image_topic, 2, true);
      } else if (first.getDataType() == "sensor_msgs/Image") {
        image_pub = nh.advertise<sensor_msgs::Image>(image_topic, 2, true);
      }
    }
  }

  rosbag::View bag_view(bag, rosbag::TopicQuery(topics));
  TerminalKeyboardPause keyboard_pause(keyboard_pause_enabled);
  for (const rosbag::MessageInstance& msg : bag_view) {
    keyboard_pause.waitWhilePaused();
    if (!ros::ok()) break;

    if (image_pub && msg.getTopic() == image_topic) {
      if (auto image = msg.instantiate<sensor_msgs::CompressedImage>()) {
        image_pub.publish(image);
      } else if (auto image = msg.instantiate<sensor_msgs::Image>()) {
        image_pub.publish(image);
      }
      ros::spinOnce();
      continue;
    }

    if (msg.getDataType() == "sensor_msgs/PointCloud2") {
      auto s = msg.instantiate<sensor_msgs::PointCloud2>();
      bievr::StampedIntensityPointcloud pointcloud;
      bievr::msgToPointcloud(*s, pointcloud);
      synchronizer.addPointcloud(pointcloud);
    }
#ifdef BIEVR_WITH_LIVOX
    else if (msg.getDataType() == "livox_ros_driver/CustomMsg") {
      auto s = msg.instantiate<livox_ros_driver::CustomMsg>();
      bievr::StampedIntensityPointcloud pointcloud;
      bievr::msgToPointcloud(*s, pointcloud);
      synchronizer.addPointcloud(pointcloud);
    }
#endif
#ifdef BIEVR_WITH_LIVOX2
    else if (msg.getDataType() == "livox_ros_driver2/CustomMsg") {
      auto s = msg.instantiate<livox_ros_driver2::CustomMsg>();
      bievr::StampedIntensityPointcloud pointcloud;
      bievr::msgToPointcloud(*s, pointcloud);
      synchronizer.addPointcloud(pointcloud);
    }
#endif
    else if (msg.getDataType() == "sensor_msgs/Imu") {
      auto s = msg.instantiate<sensor_msgs::Imu>();
      bievr::ImuMeasurement imu;
      bievr::msgToImuMeasurement(*s, imu);
      synchronizer.addImu(imu);
    }
  }

  bag.close();
  pipeline->saveMap();
  if (exporter) LOG(I, "Sample exporter saved " << exporter->saved() << " samples.");
  LOG(I, "Timings:\n" << timing::Timing::Print());
  if (keep_alive && ros::ok()) {
    ROS_INFO("Processing complete. Keeping RViz available; press Ctrl+C to exit.");
    ros::spin();
  }
  return 0;
}
