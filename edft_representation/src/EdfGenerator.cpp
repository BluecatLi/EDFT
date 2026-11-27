#include <edft_representation/EdfGenerator.h>
#include <cmath>
#include <stdexcept>

namespace edft_representation
{
EdfGenerator::EdfGenerator(ros::NodeHandle& nh, ros::NodeHandle nh_private)
{
  event_sub_ = nh.subscribe("events", 0, &EdfGenerator::eventsCallback, this);
  camera_info_sub_ = nh.subscribe("camera_info", 1, &EdfGenerator::cameraInfoCallback, this);
  sync_topic_ = nh.subscribe("sync", 1, &EdfGenerator::syncCallback, this);
  image_transport::ImageTransport transport(nh);
  responsePub_ = transport.advertise("field_response", 1);
  nh_private.param<int>("start_time_sec", startTimeSec_, 0);
  nh_private.param<int>("start_time_nsec", startTimeNsec_, 0);
  nh_private.param<int>("event_accumulate_number", eventNumber_, 500);
  nh_private.param("use_adaptive_kernel", useAdaptiveKernel_, true);
  nh_private.param("min_kernel_radius", minKernelRadius_, 3);
  nh_private.param("max_kernel_radius", maxKernelRadius_, 5);
  nh_private.param("kernel_target_pixels", kernelTargetPixels_, 8);
  if (minKernelRadius_ < 1 || maxKernelRadius_ < minKernelRadius_ ||
      maxKernelRadius_ > 64 || kernelTargetPixels_ < 1)
    throw std::invalid_argument("EDF requires 1 <= min_kernel_radius <= max_kernel_radius <= 64 and a positive kernel_target_pixels");
  if (eventNumber_ <= 0)
    throw std::invalid_argument("event_accumulate_number must be positive");
  sync_time_ = ros::Time(startTimeSec_, startTimeNsec_);
}

cv::Mat EdfGenerator::adaptiveKernelResponse(const cv::Mat& binary) const
{
  cv::Mat integral;
  cv::integral(binary, integral, CV_64F);
  std::vector<cv::Point> active;
  cv::findNonZero(binary, active);
  cv::Mat weights = cv::Mat::zeros(binary.size(), CV_32F);
  for (const cv::Point& p : active)
  {
    int radius = minKernelRadius_;
    for (; radius < maxKernelRadius_; ++radius)
    {
      const int x0 = std::max(0, p.x - radius);
      const int x1 = std::min(binary.cols, p.x + radius + 1);
      const double* top = integral.ptr<double>(std::max(0, p.y - radius));
      const double* bottom = integral.ptr<double>(std::min(binary.rows, p.y + radius + 1));
      if (bottom[x1] - bottom[x0] - top[x1] + top[x0] >= 255.0 * kernelTargetPixels_)
        break;
    }

    for (int y = std::max(0, p.y - radius + 1); y < std::min(binary.rows, p.y + radius); ++y)
    {
      float* row = weights.ptr<float>(y);
      const int dy = y - p.y;
      for (int x = std::max(0, p.x - radius + 1); x < std::min(binary.cols, p.x + radius); ++x)
      {
        const int dx = x - p.x;
        const int squared = dx * dx + dy * dy;
        if (squared < radius * radius)
          row[x] += radius - std::sqrt(static_cast<float>(squared));
      }
    }
  }
  cv::Mat response;
  cv::normalize(weights, response, 0, 255, cv::NORM_MINMAX, CV_8U);
  return response;
}

void EdfGenerator::publishEdfResponse()
{
  if (!bCamInfoAvailable_ || !responsePub_.getNumSubscribers())
    return;

  cv::Mat binary = cv::Mat::zeros(sensor_size_, CV_8U);
  for (const auto& event : events_)
    if (event.x < binary.cols && event.y < binary.rows)
      binary.at<unsigned char>(event.y, event.x) = 255;

  cv::Mat response;
  if (useAdaptiveKernel_)
    response = adaptiveKernelResponse(binary);
  else
  {
    cv::Mat weights = cv::Mat::zeros(binary.size(), CV_64F);
    assignDistances(binary, weights, 20);
    cv::normalize(weights, response, 0, 255, cv::NORM_MINMAX, CV_8U);
  }
  cv::bitwise_or(binary, response, response);

  std_msgs::Header header;
  header.stamp = events_.front().ts;
  responsePub_.publish(cv_bridge::CvImage(header, "mono8", response).toImageMsg());
}

void EdfGenerator::assignDistances(const cv::Mat& S, cv::Mat& I, int k)
{
  CV_Assert(S.size() == I.size() && S.type() == CV_8U && I.type() == CV_64F);
  const int radius = k / 2;
  const int rows = S.rows;
  const int cols = S.cols;

  struct ConeOffset { int di, dj; double w; };
  static int cachedK = -1;
  static std::vector<ConeOffset> cone;
  if (k != cachedK)
  {
    cone.clear();
    for (int i = -radius; i <= radius; ++i)
      for (int j = -radius; j <= radius; ++j)
      {
        if (i * i + j * j > radius + 1)   // Circular region check
          continue;
        const double dist = static_cast<double>(sqrt(i * i + j * j));
        cone.push_back({i, j, radius - dist});
      }
    cachedK = k;
  }

  for (int u = 0; u < rows; ++u)
  {
    const uchar* srow = S.ptr<uchar>(u);
    for (int v = 0; v < cols; ++v)
    {
      if (srow[v] == 0)
        continue;
      for (const ConeOffset& o : cone)
      {
        const int ni = u + o.di;
        const int nj = v + o.dj;
        if (ni < 0 || ni >= rows || nj < 0 || nj >= cols)
          continue;
        I.ptr<double>(ni)[nj] += o.w;
      }
    }
  }
}

void EdfGenerator::eventsCallback(const dvs_msgs::EventArray::ConstPtr& msg)
{
  if (sensor_size_.empty())
    sensor_size_ = cv::Size(msg->width, msg->height);
  events_.insert(events_.end(), msg->events.begin(), msg->events.end());
  if (events_.size() > static_cast<size_t>(eventNumber_))
    events_.erase(events_.begin(), events_.end() - eventNumber_);
}

void EdfGenerator::cameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr&)
{
  bCamInfoAvailable_ = true;
}

void EdfGenerator::syncCallback(const std_msgs::TimeConstPtr&)
{
  if (events_.size() == static_cast<size_t>(eventNumber_) && events_.back().ts >= sync_time_)
    publishEdfResponse();
}
}
