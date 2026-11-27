#include <edft_core/ObjectTracker.h>

int main(int argc, char** argv)
{
  ros::init(argc, argv, "edft_tracker");
  ros::NodeHandle nh;
  ros::NodeHandle nh_private("~");

  edft_core::ObjectTracker tracker(nh, nh_private);
  ros::spin();
  return 0;
}

