#include <edft_representation/EdfGenerator.h>

int main(int argc, char* argv[])
{
  ros::init(argc, argv, "edft_representation");

  ros::NodeHandle nh;
  ros::NodeHandle nh_private("~");

  edft_representation::EdfGenerator generator(nh, nh_private);

  ros::spin();

  return 0;
}
