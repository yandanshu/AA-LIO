#ifndef BIEVR_ROS_COMMON_PUBLISHER_BASE_H_
#define BIEVR_ROS_COMMON_PUBLISHER_BASE_H_

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <typeinfo>
#include <unordered_map>

#include "bievr_lio/common.h"
#include "bievr_lio/log++.h"
#include "bievr_lio/pipeline.h"
#include "bievr_ros_common/conversions.h"

namespace bievr {

template <typename Backend>
class PublisherBase {
 public:
  using Handle = typename Backend::Handle;

  PublisherBase(Handle handle, std::shared_ptr<Pipeline> pipeline, const std::string& ns = "")
      : backend_(std::move(handle)), ns_(ns) {
    registerTypes<Pointcloud, IntensityPointcloud, Odometry, TrajectoryPath, V3, DiagnosticText,
                  RasterImage, LineSegments, TriangleList>(pipeline);
    pipeline->registerPointcloudSubscriberCheck(
        [this](const std::string& topic) { return hasPointcloudSubscribers(topic); });
    pipeline->registerMarkerSubscriberCheck(
        [this](const std::string& topic) { return hasMarkerSubscribers(topic); });
    pipeline->registerPathSubscriberCheck(
        [this](const std::string& topic) { return hasPathSubscribers(topic); });
    pipeline->registerImageSubscriberCheck(
        [this](const std::string& topic) { return hasImageSubscribers(topic); });
  }
  virtual ~PublisherBase() = default;

  template <typename T>
  bool publish(const T& data, const Header& header, const std::string& topic,
               const std::string& child_frame = "") {
    return publishImpl(data, header, topic, child_frame);
  }

 private:
  bool hasPointcloudSubscribers(const std::string& topic) {
    if (!getOrAdvertise<typename Backend::PointCloud2>(topic)) return false;
    return publishers_[topic].subscriberCount() > 0;
  }

  bool hasMarkerSubscribers(const std::string& topic) {
    if (!getOrAdvertise<typename Backend::Marker>(topic)) return false;
    return publishers_[topic].subscriberCount() > 0;
  }

  bool hasImageSubscribers(const std::string& topic) {
    if (!getOrAdvertise<typename Backend::Image>(topic)) return false;
    return publishers_[topic].subscriberCount() > 0;
  }

  bool hasPathSubscribers(const std::string& topic) {
    if (!getOrAdvertise<typename Backend::Path>(topic)) return false;
    return publishers_[topic].subscriberCount() > 0;
  }

  bool publishImpl(const Pointcloud& cloud, const Header& header, const std::string& topic,
                   const std::string& /*child_frame*/) {
    if (!getOrAdvertise<typename Backend::PointCloud2>(topic)) return false;
    if (publishers_[topic].subscriberCount() == 0) return true;
    typename Backend::PointCloud2 msg;
    headerToMsg(header, msg.header);
    pointCloudToMsg(cloud, msg);
    publishers_[topic].publish(msg);
    return true;
  }

  bool publishImpl(const IntensityPointcloud& cloud, const Header& header, const std::string& topic,
                   const std::string& /*child_frame*/) {
    if (!getOrAdvertise<typename Backend::PointCloud2>(topic)) return false;
    if (publishers_[topic].subscriberCount() == 0) return true;
    typename Backend::PointCloud2 msg;
    headerToMsg(header, msg.header);
    pointCloudToMsg(cloud, msg);
    publishers_[topic].publish(msg);
    return true;
  }

  bool publishImpl(const RasterImage& image, const Header& header, const std::string& topic,
                   const std::string& /*child_frame*/) {
    if (!getOrAdvertise<typename Backend::Image>(topic)) return false;
    if (publishers_[topic].subscriberCount() == 0) return true;
    typename Backend::Image msg;
    headerToMsg(header, msg.header);
    msg.width = image.width;
    msg.height = image.height;
    msg.encoding = image.encoding;
    msg.is_bigendian = false;
    const uint32_t channels = (image.encoding == "rgb8" || image.encoding == "bgr8")
                                  ? 3
                                  : (image.encoding == "rgba8" || image.encoding == "bgra8")
                                        ? 4
                                        : (image.encoding == "mono16" ? 2 : 1);
    msg.step = image.width * channels;
    msg.data = image.data;
    publishers_[topic].publish(msg);
    return true;
  }

  bool publishImpl(const Odometry& odometry, const Header& header, const std::string& topic,
                   const std::string& child_frame) {
    typename Backend::Odometry odom_msg;
    if (!getOrAdvertise<typename Backend::Odometry>(topic)) return false;
    headerToMsg(header, odom_msg.header);
    odom_msg.child_frame_id = child_frame;
    transformToMsg(odometry.pose, odom_msg.pose.pose);
    vecToMsg(odometry.linear_velocity, odom_msg.twist.twist.linear);
    vecToMsg(odometry.angular_velocity, odom_msg.twist.twist.angular);
    publishers_[topic].publish(odom_msg);

    typename Backend::TransformStamped transform_msg;
    transform_msg.header = odom_msg.header;
    transform_msg.child_frame_id = child_frame;
    transformToMsg(odometry.pose, transform_msg.transform);
    backend_.sendTransform(transform_msg);
    return true;
  }

  bool publishImpl(const TrajectoryPath& path, const Header& header, const std::string& topic,
                   const std::string& /*child_frame*/) {
    if (!getOrAdvertise<typename Backend::Path>(topic)) return false;
    if (publishers_[topic].subscriberCount() == 0) return true;
    typename Backend::Path path_msg;
    headerToMsg(header, path_msg.header);
    path_msg.poses.reserve(path.poses.size());
    for (const Transform& pose : path.poses) {
      typename Backend::PoseStamped pose_msg;
      pose_msg.header = path_msg.header;
      transformToMsg(pose, pose_msg.pose);
      path_msg.poses.push_back(std::move(pose_msg));
    }
    publishers_[topic].publish(path_msg);
    return true;
  }

  bool publishImpl(const V3& vec, const Header& header, const std::string& topic,
                   const std::string& /*child_frame*/) {
    typename Backend::Vector3Stamped msg;
    if (!getOrAdvertise<typename Backend::Vector3Stamped>(topic)) return false;
    if (topic == "tunnel/axial_residual_stats" && publishers_[topic].subscriberCount() == 0) {
      return true;
    }
    headerToMsg(header, msg.header);
    vecToMsg(vec, msg.vector);
    publishers_[topic].publish(msg);
    return true;
  }

  bool publishImpl(const DiagnosticText& text, const Header& header, const std::string& topic,
                   const std::string& /*child_frame*/) {
    if (!getOrAdvertise<typename Backend::Marker>(topic)) return false;
    if (publishers_[topic].subscriberCount() == 0) return true;
    typename Backend::Marker msg;
    headerToMsg(header, msg.header);
    msg.ns = "tunnel_diagnostics";
    msg.id = 0;
    msg.type = msg.TEXT_VIEW_FACING;
    msg.action = text.text.empty() ? msg.DELETE : msg.ADD;
    msg.pose.position.x = text.position.x();
    msg.pose.position.y = text.position.y();
    msg.pose.position.z = text.position.z();
    msg.pose.orientation.w = 1.0;
    msg.scale.z = 0.45;
    msg.color.r = 1.0;
    msg.color.g = 1.0;
    msg.color.b = 1.0;
    msg.color.a = 1.0;
    msg.text = text.text;
    publishers_[topic].publish(msg);
    return true;
  }

  bool publishImpl(const LineSegments& lines, const Header& header, const std::string& topic,
                   const std::string& /*child_frame*/) {
    if (!getOrAdvertise<typename Backend::Marker>(topic)) return false;
    if (publishers_[topic].subscriberCount() == 0) return true;
    typename Backend::Marker msg;
    headerToMsg(header, msg.header);
    msg.ns = "tunnel_local_axis_debug";
    msg.id = 0;
    msg.type = msg.LINE_LIST;
    msg.action = lines.points.empty() ? msg.DELETE : msg.ADD;
    msg.pose.orientation.w = 1.0;
    msg.scale.x = std::max(1e-3, lines.width);
    msg.color.r = lines.color.x();
    msg.color.g = lines.color.y();
    msg.color.b = lines.color.z();
    msg.color.a = 1.0;
    msg.points.reserve(lines.points.size());
    for (const V3& point : lines.points) {
      msg.points.emplace_back();
      vecToMsg(point, msg.points.back());
    }
    publishers_[topic].publish(msg);
    return true;
  }

  bool publishImpl(const TriangleList& mesh, const Header& header, const std::string& topic,
                   const std::string& /*child_frame*/) {
    if (!getOrAdvertise<typename Backend::Marker>(topic)) return false;
    if (publishers_[topic].subscriberCount() == 0) return true;
    typename Backend::Marker msg;
    headerToMsg(header, msg.header);
    if (topic == "tunnel/slope_plane") {
      msg.ns = "tunnel_grade_plane";
    } else if (topic == "tunnel/semantic/projection_grid") {
      msg.ns = "tunnel_projection_grid";
    } else {
      msg.ns = "tunnel_projection_section";
    }
    msg.id = 0;
    msg.type = msg.TRIANGLE_LIST;
    msg.action = mesh.points.empty() ? msg.DELETE : msg.ADD;
    msg.pose.orientation.w = 1.0;
    msg.scale.x = 1.0;
    msg.scale.y = 1.0;
    msg.scale.z = 1.0;
    msg.color.r = mesh.color.x();
    msg.color.g = mesh.color.y();
    msg.color.b = mesh.color.z();
    msg.color.a = std::clamp(mesh.alpha, 0.0, 1.0);
    msg.points.reserve(mesh.points.size());
    for (const V3& point : mesh.points) {
      msg.points.emplace_back();
      vecToMsg(point, msg.points.back());
    }
    if (mesh.vertex_colors.size() == mesh.points.size() && !mesh.vertex_colors.empty()) {
      msg.color.a = 1.0;
      msg.colors.reserve(mesh.vertex_colors.size());
      for (const Eigen::Vector4d& rgba : mesh.vertex_colors) {
        msg.colors.emplace_back();
        msg.colors.back().r = static_cast<float>(std::clamp(rgba[0], 0.0, 1.0));
        msg.colors.back().g = static_cast<float>(std::clamp(rgba[1], 0.0, 1.0));
        msg.colors.back().b = static_cast<float>(std::clamp(rgba[2], 0.0, 1.0));
        msg.colors.back().a = static_cast<float>(std::clamp(rgba[3], 0.0, 1.0));
      }
    }
    publishers_[topic].publish(msg);
    return true;
  }

  template <typename MsgT>
  bool getOrAdvertise(const std::string& topic) {
    auto it = publishers_.find(topic);
    if (it == publishers_.end()) {
      backend_.template advertise<MsgT>(publishers_[topic], resolveTopic(topic));
    } else if (!it->second.isSameType(typeid(MsgT))) {
      LOG(W, "Publisher type mismatch for topic " << topic);
      return false;
    }
    return true;
  }

  template <typename T>
  void registerWithPipeline(std::shared_ptr<Pipeline> pipeline) {
    pipeline->registerPublisher<T>(std::bind_front(&PublisherBase::publish<T>, this));
  }

  template <typename... Ts>
  void registerTypes(std::shared_ptr<Pipeline> pipeline) {
    (registerWithPipeline<Ts>(pipeline), ...);
  }

  std::string resolveTopic(const std::string& topic) const {
    if (ns_.empty() || topic.empty() || topic.front() == '/') return topic;
    return "/" + ns_ + "/" + topic;
  }

  Backend backend_;
  std::string ns_;
  std::unordered_map<std::string, typename Backend::TypedPublisher> publishers_;
};

}  // namespace bievr

#endif  // BIEVR_ROS_COMMON_PUBLISHER_BASE_H_
