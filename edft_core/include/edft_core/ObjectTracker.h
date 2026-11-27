#ifndef EDFT_CORE_TRACKING_H
#define EDFT_CORE_TRACKING_H

#include <ros/ros.h>
#include <image_transport/image_transport.h>

#include <tf2_ros/transform_broadcaster.h>

#include <edft_core/container/CameraSystem.h>
#include <edft_core/core/RegProblemLM.h>
#include <edft_core/core/RegProblemSolverLM.h>
#include <edft_core/tools/utils.h>
#include <edft_core/tools/Visualization.h>

#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/calib3d/calib3d.hpp>
#include <cv_bridge/cv_bridge.h>

#include <map>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <future>

#include <pcl/point_types.h>
#include <pcl_ros/point_cloud.h>

#include <edft_core/core/camera_omni.h>

#include <std_msgs/Float64.h>
#include <std_msgs/Float64MultiArray.h>
#include <termios.h>   // 终端控制
#include <unistd.h>    // STDIN_FILENO 和 read/write
#include <fcntl.h>     // fcntl
#include <array>
#include <string>
#include <vector>

namespace edft_core
{
using namespace core;
enum TrackingStatus
{
  IDLE,
  WORKING
};

class ObjectTracker
{
  public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  ObjectTracker(const ros::NodeHandle& nh, const ros::NodeHandle& nh_private);
  virtual ~ObjectTracker();

  // functions regarding tracking
  void TrackingLoop();
  bool refDataTransferring();
  bool curDataTransferring();// These two data transferring functions are decoupled because the data are not updated at the same frequency.

  // topic callback functions
  void edfResponseCallback(
    const sensor_msgs::ImageConstPtr& edf_response);
  // Turns the rendered edge map + depth into the reference point cloud. Pure function of its
  // arguments plus the renderer's own snapshot of the camera, so it is safe off the tracking thread.
  void refreshDepth(const cv::Mat& edge, const cv::Mat& depth,
                    const Eigen::Matrix4d& T_world_ref,
                    pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud, cv::Mat& visImg);
  void eventsCallback(const dvs_msgs::EventArray::ConstPtr& msg);

  // results
  void publishPose(const ros::Time& t, Transformation& tr);
  void saveTrajectory(const std::string &resultDir);

  // utils
  void stampedPoseCallback(const geometry_msgs::PoseStampedConstPtr &msg);

  private:
  ros::NodeHandle nh_, pnh_;
  image_transport::ImageTransport it_;

  // subscribers and publishers
  ros::Subscriber events_left_sub_;
  ros::Subscriber edfSub_;
  ros::Subscriber stampedPose_sub_;
  image_transport::Publisher reprojMap_pub_left_;
  image_transport::Publisher pointSet_pub_, brightness_pub_;
  image_transport::Publisher EDF_PS_pub_, edfImagePub_;
  float thres = 0;

  // publishers
  ros::Publisher pose_pub_;

  // results
  std::list<Eigen::Matrix<double,4,4>, Eigen::aligned_allocator<Eigen::Matrix<double,4,4> > > lPose_;
  std::list<ros::Time> lTimestamp_;

  // offline data
  std::string dvs_frame_id_;
  std::string world_frame_id_;
  std::string calibInfoDir_;
  CameraSystem::Ptr camSysPtr_;

  // inter-thread management
  std::mutex data_mutex_;
  std::condition_variable edfCv_;   // signalled by edfResponseCallback when a new EDF response arrives

  // online data
  EdfHistory EDF_history_;
  RefPointCloudMap refPCMap_;
  RefFrame ref_;
  CurFrame cur_;

  /**** offline parameters ***/
  size_t tracking_rate_hz_;
  size_t EDF_HISTORY_LENGTH_;
  size_t REF_HISTORY_LENGTH_;
  bool bSaveTrajectory_;

  std::string resultPath_;
  std::string camIntrinsicPath_;

  Eigen::Matrix<double, 4, 4> T_world_ref_;
  Eigen::Matrix<double, 4, 4> T_world_cur_;

  /*** system objects ***/
  RegProblemType rpType_;
  TrackingStatus ets_;
  std::string EDFT_System_Status_;
  RegProblemConfig::Ptr rpConfigPtr_;
  RegProblemSolverLM rpSolver_;

  // Rasterize on a padded pinhole canvas, then apply radial distortion.
  std::string meshPath_;          // PATH_TO_LOAD_MESH (.obj)
  std::string edgeMode_;          // EDGE_MODE: "canny" or "geometric"
  double creaseAngleDeg_ = 30.0;  // CREASE_ANGLE_DEG: face-normal angle that counts as an edge (geometric mode)

  struct MeshTri
  {
    Eigen::Vector3d v[3];         // vertices, object frame
    Eigen::Vector3d n;            // unit face normal, object frame
    Eigen::Vector2d uv[3];        // texture coordinates (valid if hasUV)
    bool hasUV = false;
    int mat = -1;                 // index into materials_, -1 = none
  };
  std::vector<MeshTri> meshTris_;

  struct Material
  {
    std::string name;
    double kdGray = 255.0;        // diffuse colour as grey level (used when there is no texture)
    cv::Mat tex;                  // map_Kd as CV_8UC1, empty if none
  };
  std::vector<Material> materials_;

  int padX_ = 0, padY_ = 0;       // canvas padding so distorted corners stay inside the render
  int renderW_ = 0, renderH_ = 0; // padded canvas size
  cv::Mat distMapX_, distMapY_;   // output (distorted) pixel -> padded pinhole canvas

  int rerenderEveryN_ = 30;       // RERENDER_EVERY_N_FRAMES: re-render after N solved frames, 0 = only at start
  int framesSinceRender_ = 0;
  bool printPerf_ = false;         // PRINT_PERF: print timing statistics every 10 frames

  // Last rendered images, re-published periodically so viewers that subscribe late (rqt) still see them.
  cv::Mat lastBrightnessImg_, lastPointSetImg_;
  ros::WallTimer vizTimer_;
  void vizTimerCallback(const ros::WallTimerEvent& ev);

  // The render worker owns its buffers until the tracker swaps in a completed reference.
  std::atomic<bool> stopping_{false};
  std::thread trackingThread_;
  std::thread renderThread_;
  std::mutex renderMutex_;               // never taken while holding data_mutex_ except in commitRender()
  std::condition_variable renderCv_;
  bool renderPending_ = false;           // a request is queued for the worker
  bool renderExit_ = false;
  Eigen::Matrix4d renderReqPose_ = Eigen::Matrix4d::Identity();
  // Snapshot of cam_left_ptr_->P_. The LM solver rescales the live one per pyramid level, so the
  // worker must not read it: cam2World() depends on P_ alone, which makes a copy sufficient.
  Eigen::Matrix<double, 3, 4> renderP_ = Eigen::Matrix<double, 3, 4>::Zero();

  // Finished render, waiting for the tracking loop to pick it up.
  bool renderReady_ = false;
  Eigen::Matrix4d renderDonePose_ = Eigen::Matrix4d::Identity();
  pcl::PointCloud<pcl::PointXYZI>::Ptr renderCloud_;
  cv::Mat renderEdges_, renderPointSetImg_, renderBrightness_;

  void renderLoop();
  void requestRerender(const Eigen::Matrix4d& T_world_cur);
  bool commitRender();                   // call with data_mutex_ held
  void renderOnce(const Eigen::Matrix4d& T_world_cur);

  bool initRenderer();
  pcl::PointCloud<pcl::PointXYZRGB> modelPoints_;
  void renderPointCloud(const Eigen::Matrix4d& pose, cv::Mat& depth, cv::Mat& gray) const;
  bool loadObjMesh(const std::string& path);
  void loadMtl(const std::string& path);
  void shadeImage(const Eigen::Matrix4d& cMo, const cv::Mat& faceId, cv::Mat& gray) const;
  bool buildDistortMap();
  void rasterizeDepth(const Eigen::Matrix4d& cMo, cv::Mat& depth, cv::Mat& faceId) const;
  void geometricEdges(const cv::Mat& depth, const cv::Mat& faceId, cv::Mat& edges8) const;

  CameraOmni cam_omni;
  // T_object_camera from the yaml pose {x,y,z,qx,qy,qz,qw}.
  static Eigen::Matrix4d toHomogeneousMatrix(const double *s);
  Eigen::Matrix4d c0Mo, cMo;      // object pose in the camera frame (initial / current)

  cv::Mat edges;
  Visualization visualizor_;

  ros::Time fake_time_;

  // Motion model prediction
  Eigen::Matrix<double,4,4> T_world_prev_;  // t-2 帧
  bool bHasPrevPose_ = false;
};
}

#endif //EDFT_CORE_TRACKING_H

