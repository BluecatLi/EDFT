#ifndef EDFT_CORE_TOOLS_UTILS_H
#define EDFT_CORE_TOOLS_UTILS_H

#include <Eigen/Eigen>
#include <iostream>

#include <cv_bridge/cv_bridge.h>

#include <tf/tf.h>
#include <tf/tfMessage.h>
#include <tf/transform_datatypes.h>
#include <tf_conversions/tf_eigen.h>
#include <kindr/minimal/quat-transformation.h>

#include <dvs_msgs/Event.h>
#include <dvs_msgs/EventArray.h>

#include <opencv2/core/eigen.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <edft_core/tools/TicToc.h>

#include <pcl/point_types.h>
#include <pcl_ros/point_cloud.h>

using namespace std;
namespace edft_core
{
namespace tools
{
#define NUM_THREAD_TRACKING 1

typedef pcl::PointCloud<pcl::PointXYZI> PointCloud;
using RefPointCloudMap = std::map<ros::Time, PointCloud::Ptr>;

using Transformation = kindr::minimal::QuatTransformation;

// recursively create a directory
static inline void _mkdir(const char *dir)
{
  char tmp[256];
  char *p = NULL;
  size_t len;

  snprintf(tmp, sizeof(tmp),"%s",dir);
  len = strlen(tmp);
  if(tmp[len - 1] == '/')
    tmp[len - 1] = 0;
  for(p = tmp + 1; *p; p++)
    if(*p == '/') {
      *p = 0;
      mkdir(tmp, S_IRWXU);
      *p = '/';
    }
  mkdir(tmp, S_IRWXU);
}

}// tools
}// edft_core
#endif //EDFT_CORE_TOOLS_UTILS_H
