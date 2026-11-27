#include <yaml-cpp/yaml.h>

class CameraOmni
{
public:
    CameraOmni();
    CameraOmni(YAML::Node config);


    // focal length
    double px, py;

    // principal point
    double u0, v0;

    //xi in omni
    double xi;

    // camera size
    double height, width;

    // initial pose
    double pose[7];

    // clipping paras
    float clip_near, clip_far;

    // Distortion coefficients in configuration order: k1, k2, k3, p1, p2.
    double k[5];
};
