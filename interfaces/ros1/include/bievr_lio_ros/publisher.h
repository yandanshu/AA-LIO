#ifndef LIO_ROS_PUBLISHER_H_
#define LIO_ROS_PUBLISHER_H_

#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/TransformStamped.h>
#include <geometry_msgs/Vector3Stamped.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_broadcaster.h>
#include <visualization_msgs/Marker.h>

#include <string>
#include <typeindex>
#include <typeinfo>

#include "bievr_ros_common/publisher_base.h"

namespace bievr {

class TypedPublisher {
 public:
  TypedPublisher() : type_(std::type_index(typeid(void))) {}

  template <typename T>
  void advertise(ros::NodeHandle& nh, const std::string& topic) {
    pub_ = nh.advertise<T>(topic, 10, /*latch=*/true);
    type_ = std::type_index(typeid(T));
  }

  template <typename T>
  void publish(const T& msg) const {
    pub_.publish(msg);
  }

  size_t subscriberCount() const { return pub_.getNumSubscribers(); }

  bool isSameType(const std::type_info& type) const { return type_ == std::type_index(type); }

 private:
  ros::Publisher pub_;
  std::type_index type_;
};

struct RosBackend {
  using Handle = ros::NodeHandle;
  using TypedPublisher = bievr::TypedPublisher;
  using PointCloud2 = sensor_msgs::PointCloud2;
  using Image = sensor_msgs::Image;
  using Odometry = nav_msgs::Odometry;
  using Path = nav_msgs::Path;
  using PoseStamped = geometry_msgs::PoseStamped;
  using Vector3Stamped = geometry_msgs::Vector3Stamped;
  using TransformStamped = geometry_msgs::TransformStamped;
  using Marker = visualization_msgs::Marker;

  explicit RosBackend(Handle nh) : nh_(nh) {}

  template <typename M>
  void advertise(TypedPublisher& pub, const std::string& topic) {
    pub.template advertise<M>(nh_, topic);
  }

  void sendTransform(const TransformStamped& transform) { tf_.sendTransform(transform); }

  Handle nh_;
  tf::TransformBroadcaster tf_;
};

using Publisher = PublisherBase<RosBackend>;

}  // namespace bievr

#endif  // LIO_ROS_PUBLISHER_H_
