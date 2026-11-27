#ifndef EDFT_CORE_CORE_REGPROBLEMSOLVERLM_H
#define EDFT_CORE_CORE_REGPROBLEMSOLVERLM_H

#include <memory>
#include <chrono>
#include <edft_core/core/RegProblemLM.h>
#include <edft_core/tools/Visualization.h>
#include <edft_core/optimization/OptimizationFunctor.h>

#include <unsupported/Eigen/NonLinearOptimization>
#include <unsupported/Eigen/NumericalDiff>

#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <image_transport/image_transport.h>
#include "geometry_msgs/Twist.h"
#include <std_msgs/Float64MultiArray.h>

namespace edft_core
{
namespace core
{
enum RegProblemType
{
  REG_NUMERICAL,
  REG_ANALYTICAL
};

struct LM_statics
{
  size_t nPoints_;
  size_t nfev_;
  size_t nIter_;
};

class RegProblemSolverLM
{
  public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  RegProblemSolverLM(
    CameraSystem::Ptr& camSysPtr,
    std::shared_ptr<RegProblemConfig>& rpConfigPtr,
    RegProblemType rpType = REG_NUMERICAL,
    size_t numThread = 1);
  virtual ~RegProblemSolverLM();

  bool resetRegProblem(RefFrame* ref, CurFrame* cur);
  bool solve_numerical();// relatively slower
  bool solve_analytical();// faster

  // For test and visualization
  void setRegPublisher(image_transport::Publisher* reprojMap_pub);
  void setObjectPosePublisher(const ros::Publisher& pub) { objectPosePub_ = pub; }
  void setVerbose(bool verbose) { verbose_ = verbose; }   // timing stats + per-frame warnings
  LM_statics lmStatics_;// record LevenburgMarquardt log.
// 在 public 区域（line 53 后面）加：
void setInitPose(const Eigen::Vector3d& t_o_c, const Eigen::Quaterniond& q_o_c);

// 在 private 区域（line 71 后面）加：
Eigen::Matrix3d R_c_o_init_;
Eigen::Vector3d t_c_o_init_;
  // variables
private:
  CameraSystem::Ptr& camSysPtr_;
  std::shared_ptr<RegProblemConfig> rpConfigPtr_;
  size_t NUM_THREAD_;
  RegProblemType rpType_;

  std::shared_ptr<RegProblemLM> regProblemPtr_;
  std::shared_ptr<Eigen::NumericalDiff<RegProblemLM> > numDiff_regProblemPtr_;

  // For test
  double z_min_, z_max_;
  image_transport::Publisher *reprojMap_pub_;
  ros::Publisher objectPosePub_;
  Visualization visualizor_;
  bool bPrint_, bVisualize_;
  bool verbose_ = false;

  // Reused across frames (avoid re-allocating full-resolution buffers every solve).
  cv::Mat pyrEDF_[3], pyrDu_[3], pyrDv_[3];
  // The undistort-rectify mask is constant, so its per-level resized copies are built once.
  Eigen::MatrixXi maskLevel_[3];
  long maskKey_[4] = {-1, -1, -1, -1};   // source mask rows/cols + camera width/height it was built for
  std::chrono::steady_clock::time_point lastVizTime_{};
};
}//namespace core
}//namespace edft_core
#endif //EDFT_CORE_CORE_REGPROBLEMSOLVER2_H