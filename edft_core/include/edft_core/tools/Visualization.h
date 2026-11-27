#ifndef EDFT_CORE_TOOLS_VISUALIZATION_H
#define EDFT_CORE_TOOLS_VISUALIZATION_H

#include <Eigen/Core>
#include <opencv2/imgproc.hpp>

namespace edft_core
{

namespace tools
{

class Visualization
{
  public:
  Visualization();

  virtual ~Visualization();

  void DrawPoint(
    double val,
    double max_range,
    double min_range,
    const Eigen::Vector2d &location,
    cv::Mat &img );

  public:
  //the rgb values for a jet colormap with 256 values
  static const float r[];
  static const float g[];
  static const float b[];
};
}
}

#endif //EDFT_CORE_TOOLS_VISUALIZATION_H
