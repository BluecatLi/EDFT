#pragma once
#include <deque>
#include <ros/ros.h>
#include <std_msgs/Time.h>
#include <sensor_msgs/CameraInfo.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <opencv2/imgproc.hpp>
#include <dvs_msgs/EventArray.h>

namespace edft_representation
{
class EdfGenerator
{
public:
  EdfGenerator(ros::NodeHandle& nh, ros::NodeHandle nh_private);
private:
  void eventsCallback(const dvs_msgs::EventArray::ConstPtr&);
  void cameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr&);
  void syncCallback(const std_msgs::TimeConstPtr&);
  void publishEdfResponse();
  cv::Mat adaptiveKernelResponse(const cv::Mat&) const;
  void assignDistances(const cv::Mat&, cv::Mat&, int);
  std::deque<dvs_msgs::Event> events_;
  cv::Size sensor_size_;
  ros::Time sync_time_;
  int startTimeSec_, startTimeNsec_, eventNumber_;
  int minKernelRadius_, maxKernelRadius_, kernelTargetPixels_;
  bool useAdaptiveKernel_, bCamInfoAvailable_ = false;
  ros::Subscriber event_sub_, camera_info_sub_, sync_topic_;
  image_transport::Publisher responsePub_;
};
}
