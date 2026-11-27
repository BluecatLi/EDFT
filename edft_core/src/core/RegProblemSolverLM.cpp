#include <geometry_msgs/Pose.h>
#include <edft_core/core/RegProblemSolverLM.h>
#include <edft_core/tools/cayley.h>
#include <chrono>

namespace edft_core
{
namespace core
{
RegProblemSolverLM::RegProblemSolverLM(
  edft_core::CameraSystem::Ptr &camSysPtr,
  shared_ptr<RegProblemConfig> &rpConfigPtr,
  edft_core::core::RegProblemType rpType,
  size_t numThread):
  camSysPtr_(camSysPtr),
  rpConfigPtr_(rpConfigPtr),
  rpType_(rpType),
  NUM_THREAD_(numThread),
  bPrint_(false),
  bVisualize_(true)
{
  if(rpType_ == REG_NUMERICAL)
  {
    numDiff_regProblemPtr_ =
      std::make_shared<Eigen::NumericalDiff<RegProblemLM> >(camSysPtr_, rpConfigPtr_, NUM_THREAD_);
  }
  else if(rpType_ == REG_ANALYTICAL)
  {
    regProblemPtr_ = std::make_shared<RegProblemLM>(camSysPtr_, rpConfigPtr_, NUM_THREAD_);
  }
  else
  {
    LOG(ERROR) << "Wrong Registration Problem Type is assigned!!!";
    exit(-1);
  }
  z_min_ = 1.0 / rpConfigPtr_->invDepth_max_range_;
  z_max_ = 1.0 / rpConfigPtr_->invDepth_min_range_;

  lmStatics_.nPoints_ = 0;
  lmStatics_.nfev_ = 0;
  lmStatics_.nIter_ = 0;
  
}

RegProblemSolverLM::~RegProblemSolverLM()
{}

bool RegProblemSolverLM::resetRegProblem(RefFrame* ref, CurFrame* cur)
{
  if(verbose_ && cur->numEventsSinceLastObs_ < rpConfigPtr_->MIN_NUM_EVENTS_)
  {
    LOG(INFO) << "resetRegProblem: few events since last observation (" << cur->numEventsSinceLastObs_
              << " < MIN_NUM_EVENTS), continuing anyway.";
  }
  if( ref->vPointXYZPtr_.size() < rpConfigPtr_->BATCH_SIZE_ )
  {
    LOG(INFO) << "resetRegProblem RESET fails for no enough point cloud in the local map. "<<ref->vPointXYZPtr_.size();
    LOG(INFO) << "The system will be re-initialized";
    return false;
  }
  if(rpType_ == REG_NUMERICAL)
  {
    numDiff_regProblemPtr_->setProblem(ref, cur, false);
  }
  if(rpType_ == REG_ANALYTICAL)
  {
    regProblemPtr_->setProblem(ref, cur, true);
  }

  lmStatics_.nPoints_ = 0;
  lmStatics_.nfev_ = 0;
  lmStatics_.nIter_ = 0;
  return true;
}

bool RegProblemSolverLM::solve_numerical()
{
  Eigen::LevenbergMarquardt<Eigen::NumericalDiff<RegProblemLM>, double> lm(*numDiff_regProblemPtr_.get());
  lm.resetParameters();
  lm.parameters.ftol = 1e-3;
  lm.parameters.xtol = 1e-3;
  lm.parameters.maxfev = rpConfigPtr_->MAX_ITERATION_ * 8;

  size_t iteration = 0;
  size_t nfev = 0;
  while(true)
  {
    if(iteration >= rpConfigPtr_->MAX_ITERATION_)
      break;
    numDiff_regProblemPtr_->setStochasticSampling(
      (iteration % numDiff_regProblemPtr_->numBatches_) * rpConfigPtr_->BATCH_SIZE_, rpConfigPtr_->BATCH_SIZE_);
    Eigen::VectorXd x(6);
    x.fill(0.0);
    if(lm.minimizeInit(x) == Eigen::LevenbergMarquardtSpace::ImproperInputParameters)
    {
      LOG(ERROR) << "ImproperInputParameters for LM (Tracking)." << std::endl;
      return false;
    }

    Eigen::LevenbergMarquardtSpace::Status status = lm.minimizeOneStep(x);
    numDiff_regProblemPtr_->addMotionUpdate(2*x);

    iteration++;
    nfev += lm.nfev;

    /*************************** Visualization ************************/
    if(bVisualize_ && reprojMap_pub_ && reprojMap_pub_->getNumSubscribers() > 0)
    {
      cv::Mat reprojMap_left;
      cv::cvtColor(numDiff_regProblemPtr_->neg8_, reprojMap_left, CV_GRAY2BGR);

      // project 3D points to current frame
      Eigen::Matrix3d R_cur_ref =  numDiff_regProblemPtr_->R_.transpose();
      Eigen::Vector3d t_cur_ref = -numDiff_regProblemPtr_->R_.transpose() * numDiff_regProblemPtr_->t_;

      size_t numVisualization = std::min(numDiff_regProblemPtr_->ResItems_.size(), (size_t)2000);
      for(size_t i = 0; i < numVisualization; i++)
      {
        ResidualItem & ri = numDiff_regProblemPtr_->ResItems_[i];
        Eigen::Vector3d p_3D = R_cur_ref * ri.p_ + t_cur_ref;
        Eigen::Vector2d p_img_left;
        camSysPtr_->cam_left_ptr_->world2Cam(p_3D, p_img_left);
        double z = ri.p_[2];
        visualizor_.DrawPoint(1.0 / z, 1.0 / z_min_, 1.0 / z_max_,
                              Eigen::Vector2d(p_img_left(0), p_img_left(1)), reprojMap_left);
      }
      std_msgs::Header header;
      header.stamp = numDiff_regProblemPtr_->cur_->t_;
      sensor_msgs::ImagePtr msg = cv_bridge::CvImage(header, "bgr8", reprojMap_left).toImageMsg();
      reprojMap_pub_->publish(msg);
      
    }
    /*************************** Visualization ************************/
    if(status == 2 || status == 3)
      break;
  }
  numDiff_regProblemPtr_->setPose();
  lmStatics_.nPoints_ = numDiff_regProblemPtr_->numPoints_;
  lmStatics_.nfev_ = nfev;
  lmStatics_.nIter_ = iteration;
  return 0;
}

namespace {
struct PerfStatLM {
  std::string name; double sum=0, mx=0, mn=1e9; int n=0;
  explicit PerfStatLM(const std::string& s):name(s){}
  void add(double ms){sum+=ms;n++;if(ms>mx)mx=ms;if(ms<mn)mn=ms;}
  void report(){if(n==0)return;
    std::cout<<"[PERF-LM] "<<name<<" avg="<<sum/n<<" min="<<mn<<" max="<<mx<<" n="<<n<<" ms"<<std::endl;
    sum=0;mx=0;mn=1e9;n=0;}
};
static PerfStatLM p_pyramid("pyramid_build");
static PerfStatLM p_camscale("cam_rescale");
static PerfStatLM p_lm("lm_iters");
static int p_ctr = 0;
}

bool RegProblemSolverLM::solve_analytical()
{
  // --- Build pyramid ---
  const int numLevels = 3;
  double scales[3] = {0.25, 0.5, 1.0};           // level 0=coarsest
  int itersPerLevel[3] = {5, 2, 2};

  // Pyramid directly on the CV_16S fixed-point images computed in setProblem(), without Eigen <->
  // OpenCV copies. Coarse-level buffers are members and get reused. Running pyrDown in 16S rather
  // than 64F is 4x cheaper and quantises the coarse levels to 1/kFixedPointQ steps; the finest
  // level is the untouched full-resolution data, so the final iterations are unaffected.
  auto _t_pyr0 = std::chrono::steady_clock::now();
  pyrEDF_[numLevels-1] = regProblemPtr_->edf16_;    // headers only
  pyrDu_[numLevels-1] = regProblemPtr_->du16_;
  pyrDv_[numLevels-1] = regProblemPtr_->dv16_;
  for(int l = numLevels-2; l >= 0; l--)
  {
    cv::pyrDown(pyrEDF_[l+1], pyrEDF_[l]);
    cv::pyrDown(pyrDu_[l+1], pyrDu_[l]);
    cv::pyrDown(pyrDv_[l+1], pyrDv_[l]);
  }
  p_pyramid.add(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-_t_pyr0).count());

  // 保存原始相机参数
  size_t origWidth  = camSysPtr_->cam_left_ptr_->width_;
  size_t origHeight = camSysPtr_->cam_left_ptr_->height_;
  Eigen::Matrix<double,3,4> origP = camSysPtr_->cam_left_ptr_->P_;
  Eigen::MatrixXi& camMask = camSysPtr_->cam_left_ptr_->UndistortRectify_mask_;

  if (maskKey_[0] != camMask.rows() || maskKey_[1] != camMask.cols() ||
      maskKey_[2] != static_cast<long>(origWidth) || maskKey_[3] != static_cast<long>(origHeight))
  {
    cv::Mat maskSrc;
    cv::eigen2cv(camMask, maskSrc);
    for (int level = 0; level < numLevels; level++)
    {
      cv::Mat maskDst;
      cv::resize(maskSrc, maskDst,
                 cv::Size(static_cast<size_t>(origWidth * scales[level]),
                          static_cast<size_t>(origHeight * scales[level])),
                 0, 0, cv::INTER_NEAREST);
      cv::cv2eigen(maskDst, maskLevel_[level]);
    }
    maskKey_[0] = camMask.rows(); maskKey_[1] = camMask.cols();
    maskKey_[2] = static_cast<long>(origWidth); maskKey_[3] = static_cast<long>(origHeight);
  }

  size_t totalIter = 0;
  size_t totalNfev = 0;

  // --- Pyramid loop ---
  for(int level = 0; level < numLevels; level++)
  {
    auto _t_cam0 = std::chrono::steady_clock::now();
    double s = scales[level];

    // 缩放相机内参
    Eigen::Matrix<double,3,4> scaledP = origP;
    scaledP(0,0) *= s;  // fx
    scaledP(0,2) *= s;  // cx
    scaledP(0,3) *= s;
    scaledP(1,1) *= s;  // fy
    scaledP(1,2) *= s;  // cy
    scaledP(1,3) *= s;
    camSysPtr_->cam_left_ptr_->P_ = scaledP;
    camSysPtr_->cam_left_ptr_->width_  = static_cast<size_t>(origWidth * s);
    camSysPtr_->cam_left_ptr_->height_ = static_cast<size_t>(origHeight * s);

    // Mask for this level. When the resized mask has the camera mask's size it is identical to it
    // (nearest-neighbour resize to the same size), so nothing needs to be swapped.
    const bool swapMask = maskLevel_[level].rows() != camMask.rows() ||
                          maskLevel_[level].cols() != camMask.cols();
    if (swapMask)
      camMask.swap(maskLevel_[level]);

    // 设置当前层 EDF
    regProblemPtr_->setPyramidLevel(level, pyrEDF_[level], pyrDu_[level], pyrDv_[level], 1.0);
    p_camscale.add(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-_t_cam0).count());
    auto _t_lm0 = std::chrono::steady_clock::now();

    // LM 求解
    Eigen::LevenbergMarquardt<RegProblemLM, double> lm(*regProblemPtr_.get());
    lm.resetParameters();
    lm.parameters.ftol = 1e-3;
    lm.parameters.xtol = 1e-3;
    lm.parameters.maxfev = itersPerLevel[level] * 8;

    size_t iteration = 0;
    while(true)
    {
      if(iteration >= itersPerLevel[level])
        break;
      regProblemPtr_->setStochasticSampling(
        (iteration % regProblemPtr_->numBatches_) * rpConfigPtr_->BATCH_SIZE_,
        rpConfigPtr_->BATCH_SIZE_);
      Eigen::VectorXd x(6);
      x.fill(0.0);
      if(lm.minimizeInit(x) == Eigen::LevenbergMarquardtSpace::ImproperInputParameters)
      {
        LOG(ERROR) << "ImproperInputParameters for LM (Tracking)." << std::endl;
        // 恢复原始参数
        if (swapMask)
          camMask.swap(maskLevel_[level]);
        camSysPtr_->cam_left_ptr_->P_ = origP;
        camSysPtr_->cam_left_ptr_->width_ = origWidth;
        camSysPtr_->cam_left_ptr_->height_ = origHeight;
        regProblemPtr_->setPyramidLevel(numLevels-1, pyrEDF_[numLevels-1], pyrDu_[numLevels-1], pyrDv_[numLevels-1], 1.0);
        return false;
      }
      Eigen::LevenbergMarquardtSpace::Status status = lm.minimizeOneStep(x);
      regProblemPtr_->addMotionUpdate(2.0*x);
      iteration++;
      totalNfev += lm.nfev;
      if(status == 2 || status == 3)
        break;
    }
    if (swapMask)
      camMask.swap(maskLevel_[level]);   // give the original mask back to the camera
    p_lm.add(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-_t_lm0).count());
    totalIter += iteration;
  }

  // --- 恢复原始相机参数 ---
  camSysPtr_->cam_left_ptr_->P_ = origP;
  camSysPtr_->cam_left_ptr_->width_ = origWidth;
  camSysPtr_->cam_left_ptr_->height_ = origHeight;

  // --- T_c_o 计算和发布 ---
  Eigen::Matrix3d R_ref_cur = regProblemPtr_->R_;
  Eigen::Vector3d t_ref_cur = regProblemPtr_->t_;
  Eigen::Matrix3d R_cur_ref = R_ref_cur.transpose();
  Eigen::Vector3d t_cur_ref = -R_cur_ref * t_ref_cur;

  Eigen::Matrix3d R_c_o_cur = R_cur_ref * R_c_o_init_;
  Eigen::Vector3d t_c_o_cur = R_cur_ref * t_c_o_init_ + t_cur_ref;
  Eigen::Quaterniond q_c_o_cur(R_c_o_cur);
  q_c_o_cur.normalize();

  if (objectPosePub_.getNumSubscribers()) {
    geometry_msgs::Pose pose;
    pose.position.x = t_c_o_cur.x();
    pose.position.y = t_c_o_cur.y();
    pose.position.z = t_c_o_cur.z();
    pose.orientation.x = q_c_o_cur.x();
    pose.orientation.y = q_c_o_cur.y();
    pose.orientation.z = q_c_o_cur.z();
    pose.orientation.w = q_c_o_cur.w();
    objectPosePub_.publish(pose);
  }

  // --- 可视化: only while someone is watching, at most 10 Hz. Does not affect tracking. ---
  const auto now = std::chrono::steady_clock::now();
  if(bVisualize_ && reprojMap_pub_ && reprojMap_pub_->getNumSubscribers() > 0 &&
     now - lastVizTime_ >= std::chrono::milliseconds(33))
  {
    lastVizTime_ = now;
    cv::Mat reprojMap_left;
    cv::cvtColor(regProblemPtr_->neg8_, reprojMap_left, CV_GRAY2BGR);

    Eigen::Matrix3d R_cur_ref_vis = regProblemPtr_->R_.transpose();
    Eigen::Vector3d t_cur_ref_vis = -regProblemPtr_->R_.transpose() * regProblemPtr_->t_;

    size_t numVisualization = std::min(regProblemPtr_->ResItems_.size(), (size_t)3000);
    for(size_t i = 0; i < numVisualization; i++)
    {
      ResidualItem & ri = regProblemPtr_->ResItems_[i];
      Eigen::Vector3d p_3D = R_cur_ref_vis * ri.p_ + t_cur_ref_vis;
      Eigen::Vector3d x_hom = origP.block<3,3>(0,0) * p_3D + origP.block<3,1>(0,3);
      Eigen::Vector2d p_img_left = x_hom.head(2) / x_hom(2);
      cv::circle(reprojMap_left, cv::Point(p_img_left(0), p_img_left(1)), 2, cv::Scalar(0, 0, 255), -1);
    }

    std_msgs::Header header;
    header.stamp = regProblemPtr_->cur_->t_;
    sensor_msgs::ImagePtr vizMsg = cv_bridge::CvImage(header, "bgr8", reprojMap_left).toImageMsg();
    reprojMap_pub_->publish(vizMsg);
  }

  regProblemPtr_->setPyramidLevel(numLevels-1, pyrEDF_[numLevels-1], pyrDu_[numLevels-1], pyrDv_[numLevels-1], 1.0);

  regProblemPtr_->setPose();
  lmStatics_.nPoints_ = regProblemPtr_->numPoints_;
  lmStatics_.nfev_ = totalNfev;
  lmStatics_.nIter_ = totalIter;

  if (verbose_ && ++p_ctr % 10 == 0) {
    p_pyramid.report();
    p_camscale.report();
    p_lm.report();
  }

  return 0;
}
void RegProblemSolverLM::setRegPublisher(
  image_transport::Publisher* reprojMap_pub)
{
  reprojMap_pub_ = reprojMap_pub;
}

void RegProblemSolverLM::setInitPose(const Eigen::Vector3d& t_o_c, const Eigen::Quaterniond& q_o_c)
{
  Eigen::Matrix3d R_o_c = q_o_c.toRotationMatrix();
  R_c_o_init_ = R_o_c.transpose();
  t_c_o_init_ = -R_c_o_init_ * t_o_c;
}
}//namespace core
}//namespace edft_core
