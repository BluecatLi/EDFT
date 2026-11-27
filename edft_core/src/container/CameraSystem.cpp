#include <edft_core/container/CameraSystem.h>
#include <opencv2/core/eigen.hpp>
#include <glog/logging.h>

namespace edft_core
{
namespace container
{
PerspectiveCamera::PerspectiveCamera()
{
}
PerspectiveCamera::~PerspectiveCamera() {}

void PerspectiveCamera::setIntrinsicParameters(
  size_t width,
  size_t height,
  std::string &cameraName,
  std::string &distortion_model,
  std::vector<double> &vD,
  std::vector<double> &vK,
  std::vector<double> &vRectMat,
  std::vector<double> &vP)
{
  width_ = width;
  height_ = height;
  cameraName_ = cameraName;
  distortion_model_ = distortion_model;
  D_ = Eigen::Matrix<double,4,1>(vD.data());
  K_ = Eigen::Matrix<double,3,3,Eigen::RowMajor>(vK.data());
  RectMat_ = Eigen::Matrix<double,3,3,Eigen::RowMajor>(vRectMat.data());
  P_ = Eigen::Matrix<double,3,4,Eigen::RowMajor>(vP.data());

  preComputeRectifiedCoordinate();
}

void PerspectiveCamera::preComputeRectifiedCoordinate()
{
  cv::Mat cvKmat(3, 3, CV_64F);
  cv::Mat cvDistCoeff(1, 4, CV_64F);
  cv::Mat cvRectMat(3, 3, CV_64F);
  cv::Mat cvPmat(3, 4, CV_64F);

  cv::eigen2cv(K_, cvKmat);
  cv::eigen2cv(D_, cvDistCoeff);
  cv::eigen2cv(RectMat_, cvRectMat);
  cv::eigen2cv(P_, cvPmat);
  if (distortion_model_ == "plumb_bob")
  {
#if CV_MAJOR_VERSION >= 3
    cv::Size sensor_size(width_, height_);
    cv::initUndistortRectifyMap(cvKmat, cvDistCoeff,cvRectMat, cvPmat,
       sensor_size, CV_32FC1, undistort_map1_, undistort_map2_);
    cv::Mat cvSrcMask = cvSrcMask.ones(height_, width_, CV_32F);
    cv::Mat cvDstMask = cvSrcMask.zeros(height_, width_, CV_32F);
    cv::remap(cvSrcMask, cvDstMask, undistort_map1_, undistort_map2_, cv::INTER_LINEAR);
    cv::threshold(cvDstMask, cvDstMask, 0.999, 255, cv::THRESH_BINARY);
    cvDstMask.convertTo(cvDstMask, CV_8U);
    cv::cv2eigen(cvDstMask, UndistortRectify_mask_);
#else
    ROS_ERROR_ONCE("You need OpenCV >= 3.0 to use the equidistant camera model.");
    ROS_ERROR_ONCE("Will not publish rectified images.");
#endif
  }
  else if (distortion_model_ == "equidistant")
  {
#if CV_MAJOR_VERSION >= 3
    cv::Size sensor_size(width_, height_);
    cv::fisheye::initUndistortRectifyMap(cvKmat, cvDistCoeff, cvRectMat, cvPmat,
                   sensor_size, CV_32FC1, undistort_map1_, undistort_map2_);
    cv::Mat cvSrcMask = cvSrcMask.ones(height_, width_, CV_32F);
    cv::Mat cvDstMask = cvSrcMask.zeros(height_, width_, CV_32F);
    cv::remap(cvSrcMask, cvDstMask, undistort_map1_, undistort_map2_, cv::INTER_LINEAR);
    cv::threshold(cvDstMask, cvDstMask, 0.1, 255, cv::THRESH_BINARY);
    cvDstMask.convertTo(cvDstMask, CV_8U);
    cv::cv2eigen(cvDstMask, UndistortRectify_mask_);

#else
    ROS_ERROR_ONCE("You need OpenCV >= 3.0 to use the equidistant camera model.");
    ROS_ERROR_ONCE("Will not publish rectified images.");
#endif
  }
  else
  {
    std::cout << "wrong distortion model is provided." << std::endl;
    exit(-1);
  }

}

void
PerspectiveCamera::world2Cam(
  const Eigen::Vector3d &p,
  Eigen::Vector2d &x)
{
  Eigen::Vector3d x_hom = P_.block<3, 3>(0, 0) * p + P_.block<3, 1>(0, 3);
  x = x_hom.head(2) / x_hom(2);
}

/************************************************************/
/************************************************************/
CameraSystem::CameraSystem(const std::string& calibInfoDir, bool bPrintCalibInfo)
{
  cam_left_ptr_ = std::shared_ptr<PerspectiveCamera>(new PerspectiveCamera());
  loadCalibInfo(calibInfoDir, bPrintCalibInfo);
}
CameraSystem::~CameraSystem() {}

void CameraSystem::loadCalibInfo(const std::string &cameraSystemDir, bool bPrintCalibInfo)
{
  const std::string left_cam_calib_dir(cameraSystemDir + "/left.yaml");
  YAML::Node leftCamCalibInfo = YAML::LoadFile(left_cam_calib_dir);

  size_t width = leftCamCalibInfo["image_width"].as<int>();
  size_t height = leftCamCalibInfo["image_height"].as<int>();
  std::string cameraNameLeft = leftCamCalibInfo["camera_name"].as<std::string>();
  std::string distortion_model = leftCamCalibInfo["distortion_model"].as<std::string>();
  std::vector<double> vD_left, vK_left, vRectMat_left, vP_left;

  vD_left = leftCamCalibInfo["distortion_coefficients"]["data"].as< std::vector<double> >();
  vK_left = leftCamCalibInfo["camera_matrix"]["data"].as< std::vector<double> >();
  vRectMat_left = leftCamCalibInfo["rectification_matrix"]["data"].as< std::vector<double> >();
  vP_left = leftCamCalibInfo["projection_matrix"]["data"].as< std::vector<double> >();

  cam_left_ptr_->setIntrinsicParameters(
    width, height,
    cameraNameLeft,
    distortion_model,
    vD_left, vK_left, vRectMat_left, vP_left);
  if(bPrintCalibInfo)
    printCalibInfo();
}

void CameraSystem::printCalibInfo()
{
  LOG(INFO) << "============================================" << std::endl;
  LOG(INFO) << "Left Camera" << std::endl;
  LOG(INFO) << "--image_width: " << cam_left_ptr_->width_;
  LOG(INFO) << "--image_height: " << cam_left_ptr_->height_;
  LOG(INFO) << "--distortion model: " << cam_left_ptr_->distortion_model_;
  LOG(INFO) << "--distortion_coefficients:\n" << cam_left_ptr_->D_;
  LOG(INFO) << "--rectification_matrix:\n" <<  cam_left_ptr_->RectMat_;
  LOG(INFO) << "--projection_matrix:\n" <<  cam_left_ptr_->P_;

}

} // container

} //edft_core
