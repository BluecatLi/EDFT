#include <edft_core/core/RegProblemLM.h>
#include <edft_core/tools/cayley.h>
#include <thread>
#include <algorithm>
#include <cmath>

namespace edft_core
{
namespace core
{
#if __cplusplus < 201703L
// Pre-C++17 a constexpr static data member still needs an out-of-line definition if it is ever
// ODR-used. C++17 makes it implicitly inline, and defining it again there is deprecated.
constexpr double RegProblemLM::kFixedPointQ;
#endif

RegProblemLM::RegProblemLM(
  const CameraSystem::Ptr& camSysPtr,
  const RegProblemConfig::Ptr& rpConfig_ptr,
  size_t numThread):
  optimization::OptimizationFunctor<double>(6,0),
  camSysPtr_(camSysPtr),
  rpConfigPtr_(rpConfig_ptr),
  NUM_THREAD_(numThread),
  bPrint_(false)
{
  patchSize_ = rpConfigPtr_->patchSize_X_ * rpConfigPtr_->patchSize_Y_;
  computeJ_G(Eigen::Matrix<double,6,1>::Zero(), J_G_0_);
  bFirst = true;
  pEdfObs_ = nullptr;
}

void RegProblemLM::computeEdfCostImage(bool bComputeGrad)
{
  const cv::Mat& src8 = pEdfObs_->response->image;
  const int k = static_cast<int>(rpConfigPtr_->kernelSize_);
  if (k > 0)
  {
    cv::GaussianBlur(src8, blur8_, cv::Size(k, k), 0.0);
    cv::subtract(cv::Scalar::all(255), blur8_, neg8_);
  }
  else
  {
    cv::subtract(cv::Scalar::all(255), src8, neg8_);
  }
  // 255 - blurred is in 0..255, so kFixedPointQ times it is at most 4080: exact in int16.
  neg8_.convertTo(edf16_, CV_16S, kFixedPointQ);

  if (bComputeGrad)
  {
    cv::Sobel(neg8_, du16_, CV_16S, 1, 0, 3, kFixedPointQ);
    cv::Sobel(neg8_, dv16_, CV_16S, 0, 1, 3, kFixedPointQ);

    // int16 must hold kFixedPointQ * Sobel without clamping. The bound is data-independent
    // (+-1020 * 16 = +-16320), so checking the realised peak once per process is enough; a
    // saturated value would show up as exactly +-32767.
    static bool rangeChecked = false;
    if (!rangeChecked)
    {
      rangeChecked = true;
      double duLo = 0.0, duHi = 0.0, dvLo = 0.0, dvHi = 0.0;
      cv::minMaxLoc(du16_, &duLo, &duHi);
      cv::minMaxLoc(dv16_, &dvLo, &dvHi);
      const double peak = std::max(std::max(-duLo, duHi), std::max(-dvLo, dvHi));
      if (peak >= 32767.0)
        LOG(ERROR) << "Gradient saturated in CV_16S (peak " << peak
                   << "): reduce RegProblemLM::kFixedPointQ.";
      else
        LOG(INFO) << "kFixedPointQ = " << kFixedPointQ << ", peak stored |gradient| = " << peak
                  << " of 32767 (" << (peak > 0.0 ? 32767.0 / peak : 0.0) << "x headroom).";
    }
  }
}

void RegProblemLM::setProblem(RefFrame* ref, CurFrame* cur, bool bComputeGrad)
{
  ref_ = ref;
  // load ref's pointcloud tp vResItem
  cur_ = cur;
  T_world_ref_  = ref_->tr_.getTransformationMatrix();
  T_world_left_ = cur_->tr_.getTransformationMatrix();
  Eigen::Matrix4d T_ref_left = T_world_ref_.inverse() * T_world_left_;
  R_ = T_ref_left.block<3,3>(0,0);
  t_ = T_ref_left.block<3,1>(0,3);
  Eigen::Matrix3d R_world_ref = T_world_ref_.block<3,3>(0,0);
  Eigen::Vector3d t_world_ref = T_world_ref_.block<3,1>(0,3);

  ResItems_.clear();
  numPoints_ =ref_->vPointXYZPtr_.size();
  if(numPoints_ > rpConfigPtr_->MAX_REGISTRATION_POINTS_)
    numPoints_ = rpConfigPtr_->MAX_REGISTRATION_POINTS_;
  ResItems_.resize(numPoints_);
  if(bPrint_)
    LOG(INFO) << "num points: " << numPoints_;

  for(size_t i = 0; i < numPoints_; i++)
  {
    bool bStochasticSampling = true;
    if (bStochasticSampling)
      std::swap(ref->vPointXYZPtr_[i], ref->vPointXYZPtr_[i + rand() % (ref->vPointXYZPtr_.size() - i)]);

    // Transforms the 3D point coordinate from world frame to reference frame
    Eigen::Vector3d p_tmp((double) ref->vPointXYZPtr_[i]->x,
                          (double) ref->vPointXYZPtr_[i]->y,
                          (double) ref->vPointXYZPtr_[i]->z);
    Eigen::Vector3d p_cam = R_world_ref.transpose() * (p_tmp - t_world_ref);
    ResItems_[i].initialize(p_cam(0), p_cam(1), p_cam(2));//, var);
  
  // for stochastic sampling
  numBatches_ = std::max(ResItems_.size() / rpConfigPtr_->BATCH_SIZE_, (size_t)1);
  }
  

  // load cur's info
  pEdfObs_ = cur->pEdfObs_;
  computeEdfCostImage(bComputeGrad);
  setPyramidLevel(0, edf16_, du16_, dv16_, 1.0); // full resolution unless the solver selects a level
  // set fval dimension
  resetNumberValues(numPoints_ * patchSize_);
  if(bPrint_)
    LOG(INFO) << "RegProblemLM::setProblem succeeds.";
}

void RegProblemLM::setStochasticSampling(size_t offset, size_t N)
{
  ResItemsStochSampled_.clear();
  ResItemsStochSampled_.reserve(N);
  for(size_t i = 0;i < N;i++)
  {
    if(offset + i >= ResItems_.size())
      break;
    ResItemsStochSampled_.push_back(ResItems_[offset + i]);
  }
  numPoints_ = ResItemsStochSampled_.size();
  resetNumberValues(numPoints_ * patchSize_);
  if(bPrint_)
  {
    LOG(INFO) << "offset: " << offset;
    LOG(INFO) << "N: " << N;
    LOG(INFO) << "ResItems_.size: " << ResItems_.size();
    LOG(INFO) << "ResItemsStochSampled_.size: " << ResItemsStochSampled_.size();
  }
}

int RegProblemLM::operator()(const Eigen::Matrix<double,6,1>& x, Eigen::VectorXd& fvec) const
{
  // calculate the warping transformation (T_cur_ref))
  Eigen::Matrix4d T_warping = Eigen::Matrix4d::Identity();
  getWarpingTransformation(T_warping, x);

  // warp and calculate the residual
  std::vector<Job> jobs(NUM_THREAD_);
  for(size_t i = 0;i < NUM_THREAD_;i++)
  {
    jobs[i].pvRI_ = const_cast<ResidualItems*>(&ResItemsStochSampled_);
    jobs[i].pEdfObs_ = const_cast<EdfObservation*>(pEdfObs_);
    jobs[i].T_left_ref_ = const_cast<Eigen::Matrix4d*>(&T_warping);
    jobs[i].i_thread_ = i;
  }

  if (NUM_THREAD_ == 1)
  {
    thread(jobs[0]);   // no point spawning a thread per evaluation
  }
  else
  {
    std::vector<std::thread> threads;
    for(size_t i = 0; i < NUM_THREAD_; i++)
      threads.emplace_back(std::bind(&RegProblemLM::thread, this, jobs[i]));
    for( auto& thread : threads)
      if(thread.joinable())
        thread.join();
  }

  // assign the reweighted residual to fvec
  if(strcmp(rpConfigPtr_->LSnorm_.c_str(), "l2") == 0)
  {
    for(size_t i = 0; i < ResItemsStochSampled_.size(); i++)
    {
      ResidualItem & ri = const_cast<ResidualItem&>(ResItemsStochSampled_[i]);
      fvec.segment(i * ri.residual_.size(), ri.residual_.size()) = ri.residual_;// / sqrt(var);
    }
  }
  if(strcmp(rpConfigPtr_->LSnorm_.c_str(), "Huber") == 0)
  {
    for(size_t i = 0; i < ResItemsStochSampled_.size(); i++)
    {
      ResidualItem & ri = const_cast<ResidualItem&>(ResItemsStochSampled_[i]);
      double irls_weight = 1.0;
      if(ri.residual_(0) > rpConfigPtr_->huber_threshold_)
        irls_weight = rpConfigPtr_->huber_threshold_ / ri.residual_(0);
      fvec[i] = sqrt(irls_weight) * ri.residual_(0);
    }
  }
  return 0;
}

void
RegProblemLM::thread(Job& job ) const
{
  // load info from job
  ResidualItems & vRI = *job.pvRI_;
  const EdfObservation & EdfObs = *job.pEdfObs_;
  const Eigen::Matrix4d & T_left_ref = *job.T_left_ref_;
  size_t i_thread = job.i_thread_;
  size_t numPoint = vRI.size();
  size_t wx = rpConfigPtr_->patchSize_X_;
  size_t wy = rpConfigPtr_->patchSize_Y_;
  size_t residualDim = wx * wy;
  for(size_t i = i_thread; i < numPoint; i+= NUM_THREAD_)
  {
    ResidualItem & ri = vRI[i];
    if (ri.residual_.size() != static_cast<Eigen::Index>(residualDim))
      ri.residual_.resize(residualDim);   // every entry is written below
    Eigen::Vector2d x1_s;
    if(!reprojection(ri.p_, T_left_ref, x1_s))
      ri.residual_.setConstant(255.0);
    else if (residualDim == 1)
    {
      double v;
      if (bilinear1(lvlEDF_, x1_s, v))
        ri.residual_[0] = v;
      else
        ri.residual_.setConstant(255.0);
    }
    else
    {
      Eigen::MatrixXd tau1;
      if(patchInterpolation(lvlEDF_, x1_s, tau1))
      {
        for(size_t y = 0; y < wy; y++)
          for(size_t x = 0; x < wx; x++)
          {
            size_t index = y * wx + x;
            ri.residual_[index] = tau1(y,x);
          }
      }
      else
        ri.residual_.setConstant(255.0);
    }
  }
}

// Is this a differentiation function?
int RegProblemLM::df(const Eigen::Matrix<double,6,1>& x, Eigen::MatrixXd& fjac) const
{
  if(x != Eigen::Matrix<double,6,1>::Zero())
  {
    LOG(INFO) << "The Jacobian is not evaluated at Zero !!!!!!!!!!!!!";
    exit(-1);
  }
  fjac.resize(m_values, 6);

  // J_x = dPi_dT * dT_dInvPi * dInvPi_dx
  Eigen::Matrix3d dT_dInvPi = R_.transpose();// Explaination for the transpose() can be found below.
  Eigen::Matrix<double,3,2> dInvPi_dx_constPart;
  dInvPi_dx_constPart.setZero();
  dInvPi_dx_constPart(0,0) = 1.0 / camSysPtr_->cam_left_ptr_->P_(0,0);
  dInvPi_dx_constPart(1,1) = 1.0 / camSysPtr_->cam_left_ptr_->P_(1,1);
  Eigen::Matrix<double,3,2> J_constPart = dT_dInvPi * dInvPi_dx_constPart;

  // J_theta = dPi_dT * dT_dG * dG_dtheta
  // Assemble the Jacobian without dG_dtheta.
  Eigen::MatrixXd fjacBlock;
  fjacBlock.resize(numPoints_, 12);
  Eigen::Matrix4d T_left_ref = Eigen::Matrix4d::Identity();
  T_left_ref.block<3,3>(0,0) = R_.transpose();
  T_left_ref.block<3,1>(0,3) = -R_.transpose() * t_;

  const double P11 = camSysPtr_->cam_left_ptr_->P_(0,0);
  const double P12 = camSysPtr_->cam_left_ptr_->P_(0,1);
  const double P14 = camSysPtr_->cam_left_ptr_->P_(0,3);
  const double P21 = camSysPtr_->cam_left_ptr_->P_(1,0);
  const double P22 = camSysPtr_->cam_left_ptr_->P_(1,1);
  const double P24 = camSysPtr_->cam_left_ptr_->P_(1,3);

  for(size_t i = 0; i < numPoints_; i++)
  {
    Eigen::Vector2d x1_s;
    const ResidualItem & ri = ResItemsStochSampled_[i];
    if(!reprojection(ri.p_, T_left_ref, x1_s))
      fjacBlock.row(i) = Eigen::Matrix<double,1,12>::Zero();
    else
    {
      // obtain the exact gradient by bilinear interpolation.
      double gxv = 0.0, gyv = 0.0;
      if (patchSize_ == 1)
      {
        bilinear1(lvlDu_, x1_s, gxv);
        bilinear1(lvlDv_, x1_s, gyv);
      }
      else
      {
        Eigen::MatrixXd gx, gy;
        if (patchInterpolation(lvlDu_, x1_s, gx)) gxv = gx(0,0);
        if (patchInterpolation(lvlDv_, x1_s, gy)) gyv = gy(0,0);
      }
      Eigen::Vector2d grad = Eigen::Vector2d(gxv/8, gyv/8);//8 is the normalization factor for 3x3 sobel filter.

      Eigen::Matrix<double,2,3> dPi_dT;
      dPi_dT.setZero();
      dPi_dT.block<2,2>(0,0) = camSysPtr_->cam_left_ptr_->P_.block<2,2>(0,0) / ri.p_(2);
      const double z2 = pow(ri.p_(2),2);
      dPi_dT(0,2) = -(P11 * ri.p_(0) + P12 * ri.p_(1) + P14) / z2;
      dPi_dT(1,2) = -(P21 * ri.p_(0) + P22 * ri.p_(1) + P24) / z2;

      // assemble dT_dG
      Eigen::Matrix<double,3,12> dT_dG;
      dT_dG.setZero();
      dT_dG.block<3,3>(0,0) = ri.p_(0) * Eigen::Matrix3d::Identity();
      dT_dG.block<3,3>(0,3) = ri.p_(1) * Eigen::Matrix3d::Identity();
      dT_dG.block<3,3>(0,6) = ri.p_(2) * Eigen::Matrix3d::Identity();
      dT_dG.block<3,3>(0,9) = Eigen::Matrix3d::Identity();
      fjacBlock.row(i) = grad.transpose() * dPi_dT * J_constPart * dPi_dT * dT_dG * ri.p_(2);//ri.p_(2) refers to 1/rho_i which is actually coming with dInvPi_dx.
    }
  }
  // assemble with dG_dtheta
  fjac = -fjacBlock * J_G_0_;
  // The explanation for the factor -1 is as follows. The transformation recovered from dThetha
  // is T_right_left (R_, t_). However, the one used for warping is T_left_right (R_.transpose(), -R.transpose() * t).
  // Thus, R_.transpose() is used as dT_dInvPi. Besides, J_theta = dPi_dT * dT_dG' * dG'_dG * dG_dtheta. G'(dtheta) recovers
  // the motion for the warping, namely R_.transpose(), -R.transpose() * t.
  //          /                                 \
  //          | 1 0 0 0 0 0 0 0 0       | 0 0 0 |
  //          | 0 0 0 1 0 0 0 0 0       | 0 0 0 |
  //          | 0 0 0 0 0 0 1 0 0       | 0 0 0 |
  //          | 0 1 0 0 0 0 0 0 0       | 0 0 0 |
  //          | 0 0 0 0 1 0 0 0 0       | 0 0 0 |
  // dG'_dG = | 0 0 0 0 0 0 0 1 0       | 0 0 0 |
  //          | 0 0 1 0 0 0 0 0 0       | 0 0 0 |
  //          | 0 0 0 0 0 1 0 0 0       | 0 0 0 |
  //          | 0 0 0 0 0 0 0 0 1       | 0 0 0 |
  //          | -tx -ty -tz 0 0 0 0 0 0 | -r_{11} -r_{21} -r_{31}|
  //          | 0 0 0 -tx -ty -tz 0 0 0 | -r_{12} -r_{22} -r_{32}|
  //          | 0 0 0 0 0 0 -tx -ty -tz | -r_{13} -r_{23} -r_{33}|
  //          \                                                  / 12 x 12
  // The linearization is performed around dtheta = 0, thus tx = ty = tz = 0, r_{ii} = 1, r_{ij} = 0.
  // dG'_dG * dG_dtheta = -dG_dtheta. This explains where is "-1" from.

  return 0;
}

void
RegProblemLM::computeJ_G(const Eigen::Matrix<double,6,1>&x, Eigen::Matrix<double,12,6>& J_G)
{
  assert( x.size() == 6 );
  assert( J_G.rows() == 12 && J_G.cols() == 6 );
  double c1, c2, c3, k;
  double c1_sq, c2_sq, c3_sq, k_sq;
  c1 = x(0);c2 = x(1);c3 = x(2);
  c1_sq = pow(c1,2); c2_sq = pow(c2,2); c3_sq = pow(c3,2);
  k = 1 + pow(c1,2) + pow(c2,2) + pow(c3,2);
  k_sq = pow(k,2);
  Eigen::Matrix3d A1, A2, A3;
  // A1
  A1(0,0) = 2*c1 / k  - 2*c1*(1 + c1_sq - c2_sq - c3_sq) / k_sq;
  A1(0,1) = -2*c2 / k - 2*c2*(1 + c1_sq - c2_sq - c3_sq) / k_sq;
  A1(0,2) = -2*c3 / k - 2*c3*(1 + c1_sq - c2_sq - c3_sq) / k_sq;
  A1(1,0) = 2*c2 / k - 4*c1*(c1*c2 + c3) / k_sq;
  A1(1,1) = 2*c1 / k - 4*c2*(c1*c2 + c3) / k_sq;
  A1(1,2) = 2 / k    - 4*c3*(c1*c2 + c3) / k_sq;
  A1(2,0) = 2*c3 / k - 4*c1*(c1*c3 - c2) / k_sq;
  A1(2,1) = -2 / k   + 4*c2*(c1*c3 - c2) / k_sq;
  A1(2,2) = 2*c1 / k - 4*c3*(c1*c3 - c2) / k_sq;
  //A2
  A2(0,0) = 2*c2 / k - 4*c1*(c1*c2 - c3) / k_sq;
  A2(0,1) = 2*c1 / k - 4*c2*(c1*c2 - c3) / k_sq;
  A2(0,2) = -2 / k   - 4*c3*(c1*c2 - c3) / k_sq;
  A2(1,0) = -2*c1 / k - 2*c1*(1 - c1_sq + c2_sq - c3_sq) / k_sq;
  A2(1,1) = 2*c2 / k  - 2*c2*(1 - c1_sq + c2_sq - c3_sq) / k_sq;
  A2(1,2) = -2*c3 / k - 2*c3*(1 - c1_sq + c2_sq - c3_sq) / k_sq;
  A2(2,0) = 2 / k    - 4*c1*(c1 + c2*c3) / k_sq;
  A2(2,1) = 2*c3 / k - 4*c2*(c1 + c2*c3) / k_sq;
  A2(2,2) = 2*c2 / k - 4*c3*(c1 + c2*c3) / k_sq;
  //A3
  A3(0,0) = 2*c3 / k - 4*c1*(c2 + c1*c3) / k_sq;
  A3(0,1) = 2 / k    - 4*c2*(c2 + c1*c3) / k_sq;
  A3(0,2) = 2*c1 / k - 4*c3*(c2 + c1*c3) / k_sq;
  A3(1,0) = -2 / k   - 4*c1*(c2*c3 - c1) / k_sq;
  A3(1,1) = 2*c3 / k - 4*c2*(c2*c3 - c1) / k_sq;
  A3(1,2) = 2*c2 / k - 4*c3*(c2*c3 - c1) / k_sq;
  A3(2,0) = -2*c1 / k - 2*c1*(1 - c1_sq - c2_sq + c3_sq) / k_sq;
  A3(2,1) = -2*c2 / k - 2*c2*(1 - c1_sq - c2_sq + c3_sq) / k_sq;
  A3(2,2) = 2*c3 / k  - 2*c3*(1 - c1_sq - c2_sq + c3_sq) / k_sq;

  Eigen::Matrix3d O33 = Eigen::MatrixXd::Zero(3,3);
  Eigen::Matrix3d I33 = Eigen::MatrixXd::Identity(3,3);
  J_G.block<3,3>(0,0) = A1;  J_G.block<3,3>(0,3) = O33;
  J_G.block<3,3>(3,0) = A2;  J_G.block<3,3>(3,3) = O33;
  J_G.block<3,3>(6,0) = A3;  J_G.block<3,3>(6,3) = O33;
  J_G.block<3,3>(9,0) = O33; J_G.block<3,3>(9,3) = I33;
}

void
RegProblemLM::getWarpingTransformation(
  Eigen::Matrix4d& warpingTransf,
  const Eigen::Matrix<double, 6, 1>& x) const
{
  // To calcuate R_cur_ref, t_cur_ref
  Eigen::Matrix3d R_cur_ref;
  Eigen::Vector3d t_cur_ref;
  // get delta cayley paramters (this corresponds to the delta motion of the ref frame)
  Eigen::Vector3d dc = x.block<3,1>(0,0);
  Eigen::Vector3d dt = x.block<3,1>(3,0);
  // add rotation
  Eigen::Matrix3d dR = tools::cayley2rot(dc);
  Eigen::Matrix3d newR = dR.transpose() * R_.transpose();
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(newR, Eigen::ComputeFullU | Eigen::ComputeFullV );
  R_cur_ref = svd.matrixU() * svd.matrixV().transpose();
  if( R_cur_ref.determinant() < 0.0 )
  {
    LOG(INFO) << "oops the matrix is left-handed\n";
    exit(-1);
  }
  t_cur_ref = -R_cur_ref * ( dt + dR * t_ );
  warpingTransf.block<3,3>(0,0) = R_cur_ref;
  warpingTransf.block<3,1>(0,3) = t_cur_ref;
}

void
RegProblemLM::addMotionUpdate(const Eigen::Matrix<double, 6, 1>& dx)
{
  // To update R_, t_
  Eigen::Vector3d dc = dx.block<3,1>(0,0);
  Eigen::Vector3d dt = dx.block<3,1>(3,0);
  // add rotation
  Eigen::Matrix3d dR = tools::cayley2rot(dc);
  Eigen::Matrix3d newR = R_ * dR;
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(newR, Eigen::ComputeFullU | Eigen::ComputeFullV );
  R_ = svd.matrixU() * svd.matrixV().transpose();
  t_ = dt + dR * t_;
}

void RegProblemLM::setPose()
{
  T_world_left_.block<3,3>(0,0) = T_world_ref_.block<3,3>(0,0) * R_;
  T_world_left_.block<3,1>(0,3) = T_world_ref_.block<3,3>(0,0) * t_
                                  + T_world_ref_.block<3,1>(0,3);
  cur_->tr_ = Transformation(T_world_left_);
}

bool RegProblemLM::isValidPatch(
  Eigen::Vector2d& patchCentreCoord,
  Eigen::MatrixXi& mask,
  size_t wx,
  size_t wy) const
{
  if (patchCentreCoord(0) < (wx-1)/2 ||
      patchCentreCoord(0) > camSysPtr_->cam_left_ptr_->width_  - (wx-1)/2 - 1||
      patchCentreCoord(1) < (wy-1)/2 ||
      patchCentreCoord(1) > camSysPtr_->cam_left_ptr_->height_ - (wy-1)/2 - 1)
    return false;
  if(mask(patchCentreCoord(1)-(wy-1)/2, patchCentreCoord(0)-(wx-1)/2) < 125)
    return false;
  if(mask(patchCentreCoord(1)-(wy-1)/2, patchCentreCoord(0)+(wx-1)/2) < 125)
    return false;
  if(mask(patchCentreCoord(1)+(wy-1)/2, patchCentreCoord(0)-(wx-1)/2) < 125)
    return false;
  if(mask(patchCentreCoord(1)+(wy-1)/2, patchCentreCoord(0)+(wx-1)/2) < 125)
    return false;
  return true;
}

bool RegProblemLM::reprojection(
  const Eigen::Vector3d& p,
  const Eigen::Matrix4d& warpingTransf,
  Eigen::Vector2d &x1_s) const
{
  // transfer to left DVS coordinate
  Eigen::Vector3d p_left =
    warpingTransf.block<3, 3>(0, 0) * p + warpingTransf.block<3, 1>(0, 3);
  camSysPtr_->cam_left_ptr_->world2Cam(p_left, x1_s);
  if(!isValidPatch(x1_s, camSysPtr_->cam_left_ptr_->UndistortRectify_mask_,
                   rpConfigPtr_->patchSize_X_, rpConfigPtr_->patchSize_Y_))
    return false;
  return true;
}

bool RegProblemLM::patchInterpolation(
  const Eigen::MatrixXd &img,
  const Eigen::Vector2d &location,
  Eigen::MatrixXd &patch,
  bool debug) const
{
  int wx = rpConfigPtr_->patchSize_X_;
  int wy = rpConfigPtr_->patchSize_Y_;
  // compute SrcPatch_UpLeft coordinate and SrcPatch_DownRight coordinate
  // check patch bourndary is inside img boundary
  Eigen::Vector2i SrcPatch_UpLeft, SrcPatch_DownRight;
  SrcPatch_UpLeft << floor(location[0]) - (wx - 1) / 2, floor(location[1]) - (wy - 1) / 2;
  SrcPatch_DownRight << floor(location[0]) + (wx - 1) / 2, floor(location[1]) + (wy - 1) / 2;

  if (SrcPatch_UpLeft[0] < 0 || SrcPatch_UpLeft[1] < 0)
  {
    if(debug)
    {
      LOG(INFO) << "patchInterpolation 1: " << SrcPatch_UpLeft.transpose();
    }
    return false;
  }
  if (SrcPatch_DownRight[0] >= img.cols() || SrcPatch_DownRight[1] >= img.rows())
  {
    if(debug)
    {
      LOG(INFO) << "patchInterpolation 2: " << SrcPatch_DownRight.transpose();
    }
    return false;
  }

  // compute q1 q2 q3 q4
  Eigen::Vector2d double_indices;
  double_indices << location[1], location[0];

  std::pair<int, int> lower_indices(floor(double_indices[0]), floor(double_indices[1]));
  std::pair<int, int> upper_indices(lower_indices.first + 1, lower_indices.second + 1);

  double q1 = upper_indices.second - double_indices[1];
  double q2 = double_indices[1] - lower_indices.second;
  double q3 = upper_indices.first - double_indices[0];
  double q4 = double_indices[0] - lower_indices.first;

  // extract Src patch, size (wy+1) * (wx+1)
  int wx2 = wx + 1;
  int wy2 = wy + 1;
  if (SrcPatch_UpLeft[1] + wy >= img.rows() || SrcPatch_UpLeft[0] + wx >= img.cols())
  {
    if(debug)
    {
      LOG(INFO) << "patchInterpolation 3: " << SrcPatch_UpLeft.transpose()
                << ", location: " << location.transpose()
                << ", floor(location[0]): " << floor(location[0])
                << ", (wx - 1) / 2: " << (wx - 1) / 2
                << ", ans: " << floor(location[0]) - (wx - 1) / 2
                << ", wx: " << wx << " wy: " << wy
                << ", img.row: " << img.rows() << " img.col: " << img.cols();
    }
    return false;
  }
  Eigen::MatrixXd SrcPatch = img.block(SrcPatch_UpLeft[1], SrcPatch_UpLeft[0], wy2, wx2);

  // Compute R, size (wy+1) * wx.
  Eigen::MatrixXd R;
  R = q1 * SrcPatch.block(0, 0, wy2, wx) + q2 * SrcPatch.block(0, 1, wy2, wx);

  // Compute F, size wy * wx.
  patch = q3 * R.block(0, 0, wy, wx) + q4 * R.block(1, 0, wy, wx);
  return true;
}

void RegProblemLM::setPyramidLevel(int level,
                                   const cv::Mat& EDF_negative,
                                   const cv::Mat& dEDF_du,
                                   const cv::Mat& dEDF_dv,
                                   double scale)
{
  pyramidScale_ = scale;
  lvlEDF_ = EDF_negative;   // shallow headers, no copy
  lvlDu_ = dEDF_du;
  lvlDv_ = dEDF_dv;
}

bool RegProblemLM::bilinear1(const cv::Mat &img, const Eigen::Vector2d &location, double &out) const
{
  // Same checks and the same floating-point operations, in the same order, as
  // patchInterpolation() with wx = wy = 1. img holds kFixedPointQ times the value; the single
  // division at the end undoes that without changing a bit, because kFixedPointQ is a power of two.
  CV_DbgAssert(img.type() == CV_16S);
  const int x0 = static_cast<int>(std::floor(location[0]));
  const int y0 = static_cast<int>(std::floor(location[1]));
  if (x0 < 0 || y0 < 0)
    return false;
  if (x0 >= img.cols || y0 >= img.rows)
    return false;
  if (y0 + 1 >= img.rows || x0 + 1 >= img.cols)
    return false;

  const double q1 = (x0 + 1) - location[0];
  const double q2 = location[0] - x0;
  const double q3 = (y0 + 1) - location[1];
  const double q4 = location[1] - y0;

  const short* r0 = img.ptr<short>(y0);
  const short* r1 = img.ptr<short>(y0 + 1);
  const double R0 = q1 * static_cast<double>(r0[x0]) + q2 * static_cast<double>(r0[x0 + 1]);
  const double R1 = q1 * static_cast<double>(r1[x0]) + q2 * static_cast<double>(r1[x0 + 1]);
  out = (q3 * R0 + q4 * R1) / kFixedPointQ;
  return true;
}

bool RegProblemLM::patchInterpolation(
  const cv::Mat &img,
  const Eigen::Vector2d &location,
  Eigen::MatrixXd &patch,
  bool debug) const
{
  CV_DbgAssert(img.type() == CV_16S);
  const int wx = rpConfigPtr_->patchSize_X_;
  const int wy = rpConfigPtr_->patchSize_Y_;
  const int ulx = static_cast<int>(std::floor(location[0])) - (wx - 1) / 2;
  const int uly = static_cast<int>(std::floor(location[1])) - (wy - 1) / 2;
  const int drx = static_cast<int>(std::floor(location[0])) + (wx - 1) / 2;
  const int dry = static_cast<int>(std::floor(location[1])) + (wy - 1) / 2;
  if (ulx < 0 || uly < 0)
    return false;
  if (drx >= img.cols || dry >= img.rows)
    return false;
  if (uly + wy >= img.rows || ulx + wx >= img.cols)
    return false;

  const int lx = static_cast<int>(std::floor(location[0]));
  const int ly = static_cast<int>(std::floor(location[1]));
  const double q1 = (lx + 1) - location[0];
  const double q2 = location[0] - lx;
  const double q3 = (ly + 1) - location[1];
  const double q4 = location[1] - ly;

  patch.resize(wy, wx);
  for (int r = 0; r < wy; ++r)
  {
    const short* a = img.ptr<short>(uly + r);
    const short* b = img.ptr<short>(uly + r + 1);
    for (int c = 0; c < wx; ++c)
    {
      const double R0 = q1 * static_cast<double>(a[ulx + c]) + q2 * static_cast<double>(a[ulx + c + 1]);
      const double R1 = q1 * static_cast<double>(b[ulx + c]) + q2 * static_cast<double>(b[ulx + c + 1]);
      patch(r, c) = (q3 * R0 + q4 * R1) / kFixedPointQ;
    }
  }
  return true;
}

}
}