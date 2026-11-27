#include <edft_core/ObjectTracker.h>
#include <edft_core/tools/TicToc.h>
#include <edft_core/tools/params_helper.h>
#include <minkindr_conversions/kindr_tf.h>
#include <tf/transform_broadcaster.h>
#include <sys/stat.h>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <limits>
#include <map>
#include <algorithm>
#include <atomic>
#include <opencv2/imgcodecs.hpp>
#include <pcl/io/ply_io.h>
#include <pcl/filters/voxel_grid.h>

namespace edft_core
{

// ===== PERF timing helpers =====
namespace {

std::atomic<unsigned long> g_eventsSinceLastObs{0};

std::atomic<unsigned long> g_edfCbCount{0};
std::atomic<long long> g_edfLastArrivalNs{0};   // steady_clock ns at the last callback entry
std::atomic<long long> g_edfCbGapMaxNs{0};      // largest interval between consecutive entries
std::atomic<long long> g_edfCbBodyMaxNs{0};     // longest single callback body
// EDF_history_ is a std::map keyed by stamp, and std::map::emplace is a no-op when the key already
// exists. A duplicate stamp therefore drops the EDF response silently and leaves rbegin() -- which
// is what the tracking loop compares against -- exactly where it was.
std::atomic<unsigned long> g_edfDupCount{0};    // emplace calls that inserted nothing
std::atomic<unsigned long> g_edfOlderCount{0};  // arrivals whose stamp was <= the newest already in

struct PerfStat {
  std::string name;
  double sum = 0, mx = 0, mn = 1e9;
  int n = 0;
  explicit PerfStat(const std::string& s) : name(s) {}
  void add(double ms) {
    sum += ms; n++;
    if (ms > mx) mx = ms;
    if (ms < mn) mn = ms;
  }
  void report() {
    if (n == 0) return;
    std::cout << "[PERF] " << name
              << " avg=" << sum/n
              << " min=" << mn
              << " max=" << mx
              << " n=" << n << " ms" << std::endl;
    sum = 0; mx = 0; mn = 1e9; n = 0;
  }
};
static PerfStat perf_lock("lock_wait");
static PerfStat perf_transfer("data_transfer");
static PerfStat perf_reset("resetRegProblem");
static PerfStat perf_solve("solve");
static PerfStat perf_publish("publish");
static PerfStat perf_rerender("rerender");
static PerfStat perf_loop("loop_total");
static int perf_frame_counter = 0;

void cam2WorldP(const Eigen::Matrix<double, 3, 4>& P,
                const Eigen::Vector2d& x, double invDepth, Eigen::Vector3d& p)
{
  double z = 1.0 / invDepth;
  Eigen::Matrix<double, 4, 1> x_ss;
  x_ss << x(0),
    x(1),
    1,
    1;
  Eigen::Vector4d temp;
  temp << 0, 0, 0, z;// this z is correct
  Eigen::Matrix<double, 4, 4> P_tilde;
  P_tilde.block<3, 4>(0, 0) = P;
  P_tilde.block<1, 4>(3, 0) = temp;
  Eigen::Vector4d p_s = z * P_tilde.inverse() * x_ss;
  p = p_s.block<3, 1>(0, 0) / p_s(3); // This normalization by the last element is not necessary.
}

Eigen::Matrix4d rigidInverse(const Eigen::Matrix4d& T)
{
  Eigen::Matrix4d I = Eigen::Matrix4d::Identity();
  const Eigen::Matrix3d Rt = T.block<3, 3>(0, 0).transpose();
  I.block<3, 3>(0, 0) = Rt;
  I.block<3, 1>(0, 3) = -Rt * T.block<3, 1>(0, 3);
  return I;
}
}  // namespace

ObjectTracker::ObjectTracker(
  const ros::NodeHandle &nh,
  const ros::NodeHandle &nh_private):
  nh_(nh),
  pnh_(nh_private),
  it_(nh),
  calibInfoDir_(tools::param(pnh_, "calibInfoDir", std::string(""))),
  camSysPtr_(new CameraSystem(calibInfoDir_, false)),
  rpConfigPtr_(new RegProblemConfig(
    tools::param(pnh_, "patch_size_X", 25),
    tools::param(pnh_, "patch_size_Y", 25),
    tools::param(pnh_, "kernelSize", 15),
    tools::param(pnh_, "LSnorm", std::string("l2")),
    tools::param(pnh_, "huber_threshold", 10.0),
    tools::param(pnh_, "invDepth_min_range", 0.0),
    tools::param(pnh_, "invDepth_max_range", 0.0),
    tools::param(pnh_, "MIN_NUM_EVENTS", 1000),
    tools::param(pnh_, "MAX_REGISTRATION_POINTS", 500),
    tools::param(pnh_, "BATCH_SIZE", 200),
    tools::param(pnh_, "MAX_ITERATION", 10))),
  rpType_((RegProblemType)((size_t)tools::param(pnh_, "RegProblemType", 0))),
  rpSolver_(camSysPtr_, rpConfigPtr_, rpType_, NUM_THREAD_TRACKING),
  EDFT_System_Status_("INITIALIZATION"),
  ets_(IDLE),
  fake_time_(ros::Time(1.0))
{
  // offline data
  dvs_frame_id_   = tools::param(pnh_, "dvs_frame_id", std::string("dvs"));
  world_frame_id_ = tools::param(pnh_, "world_frame_id", std::string("world"));

  // online parameters
  tracking_rate_hz_     = tools::param(pnh_, "tracking_rate_hz", 100);
  EDF_HISTORY_LENGTH_    = tools::param(pnh_, "EDF_HISTORY_LENGTH", 100);
  REF_HISTORY_LENGTH_   = tools::param(pnh_, "REF_HISTORY_LENGTH", 5);
  bSaveTrajectory_      = tools::param(pnh_, "SAVE_TRAJECTORY", false);
  resultPath_           = tools::param(pnh_, "PATH_TO_SAVE_TRAJECTORY", std::string());
  camIntrinsicPath_     = tools::param(pnh_, "PATH_TO_CAMERA_INTRINSICS", std::string());
  nh_.setParam("/EDFT_SYSTEM_STATUS", EDFT_System_Status_);

  // online data callbacks
  // Queue 10, not 0. A queue of 0 is unbounded: when the callback thread fell behind, the backlog
  // grew without limit instead of shedding load, so event callbacks kept the thread busy and time
  // surfaces were dropped from the message_filters queue. The callback is now O(1), so 10 is ample.
  events_left_sub_ = nh_.subscribe<dvs_msgs::EventArray>(
    "events_left", 10, &ObjectTracker::eventsCallback, this);
  edfSub_ = nh_.subscribe("edf_response", 10, &ObjectTracker::edfResponseCallback, this);
  pose_pub_ = nh_.advertise<geometry_msgs::PoseStamped>("/edft_tracking/pose_pub", 1);
  stampedPose_sub_ = nh_.subscribe("stamped_pose", 0, &ObjectTracker::stampedPoseCallback, this);
  // Latched: the render happens right at start-up (and possibly only once), usually before
  // rqt has subscribed. Latching lets late subscribers still receive the last image.
  pointSet_pub_   = it_.advertise("/Depth_Pointset", 1, true);
  brightness_pub_ = it_.advertise("/Brightness", 1, true);
  // Re-publish the last rendered images at 2 Hz while someone is watching (see vizTimerCallback).
  vizTimer_ = nh_.createWallTimer(ros::WallDuration(0.5), &ObjectTracker::vizTimerCallback, this);
  edfImagePub_ = it_.advertise("edft/edf", 1);
  EDF_PS_pub_     = it_.advertise("PS_on_EDF", 1);

  // Camera model (intrinsics + radial k1 + initial object pose)
  cam_omni = CameraOmni(YAML::LoadFile(camIntrinsicPath_));

  // Renderer parameters
  meshPath_ = tools::param(pnh_, "PATH_TO_LOAD_MESH", std::string());
  edgeMode_ = tools::param(pnh_, "EDGE_MODE", std::string("canny"));
  rerenderEveryN_ = tools::param(pnh_, "RERENDER_EVERY_N_FRAMES", 30);
  creaseAngleDeg_ = tools::param(pnh_, "CREASE_ANGLE_DEG", 30.0);
  printPerf_      = tools::param(pnh_, "PRINT_PERF", false);
  rpSolver_.setVerbose(printPerf_);

  cMo = rigidInverse(toHomogeneousMatrix(cam_omni.pose));
  thres = 15.0;

  // Save the initial object pose; per-frame relative motion is applied to this.
  c0Mo = cMo;

  // For visualization and test
  reprojMap_pub_left_ = it_.advertise("edft/reprojection", 1);
  rpSolver_.setRegPublisher(&reprojMap_pub_left_);
  rpSolver_.setObjectPosePublisher(nh_.advertise<geometry_msgs::Pose>("/edft/object_pose", 1));

  // Tracker
  T_world_cur_ = Eigen::Matrix<double,4,4>::Identity();

  // Initial pose for solver and world<-object reference — must be set before the thread starts.

  Eigen::Vector3d t_o_c(cam_omni.pose[0], cam_omni.pose[1], cam_omni.pose[2]);
  Eigen::Quaterniond q_o_c(cam_omni.pose[6], cam_omni.pose[3], cam_omni.pose[4], cam_omni.pose[5]);
  rpSolver_.setInitPose(t_o_c, q_o_c);

  // The renderer is initialised inside TrackingLoop's thread. Start the thread last.
  trackingThread_ = std::thread(&ObjectTracker::TrackingLoop, this);
}

ObjectTracker::~ObjectTracker()
{
  stopping_ = true;
  edfCv_.notify_all();
  if (trackingThread_.joinable()) trackingThread_.join();
  {
    std::lock_guard<std::mutex> lock(renderMutex_);
    renderExit_ = true;
  }
  renderCv_.notify_all();
  if (renderThread_.joinable())
    renderThread_.join();

  pose_pub_.shutdown();
  pointSet_pub_.shutdown();
  EDF_PS_pub_.shutdown();
  brightness_pub_.shutdown();
}

int kbhit()
{
  struct termios oldt, newt;
  int ch;
  int oldf;

  tcgetattr(STDIN_FILENO, &oldt);
  newt = oldt;
  newt.c_lflag &= ~(ICANON | ECHO);  // disable canonical mode and echo
  tcsetattr(STDIN_FILENO, TCSANOW, &newt);
  oldf = fcntl(STDIN_FILENO, F_GETFL, 0);
  fcntl(STDIN_FILENO, F_SETFL, oldf | O_NONBLOCK);

  ch = getchar();

  tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
  fcntl(STDIN_FILENO, F_SETFL, oldf);

  if (ch != EOF)
  {
    ungetc(ch, stdin);
    return 1;
  }
  return 0;
}

char getch()
{
  struct termios oldt, newt;
  char ch;
  tcgetattr(STDIN_FILENO, &oldt);
  newt = oldt;
  newt.c_lflag &= ~(ICANON | ECHO);  // turn off echo and canonical mode
  tcsetattr(STDIN_FILENO, TCSANOW, &newt);
  ch = getchar();
  tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
  return ch;
}

void ObjectTracker::TrackingLoop()
{
  if (!initRenderer())
  {
    ROS_FATAL("[Renderer] initialisation failed, tracking thread exits.");
    ros::shutdown();
    return;
  }
  // Snapshot the projection matrix before the solver ever rescales it, then do the first render
  // synchronously so a reference cloud exists before tracking starts.
  renderP_ = camSysPtr_->cam_left_ptr_->P_;
  renderOnce(cur_.tr_.getTransformationMatrix());
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    commitRender();
  }
  renderThread_ = std::thread(&ObjectTracker::renderLoop, this);

  bool started = false;

  // --- gap diagnostics -------------------------------------------------------------------------
  // perf_loop only sees iterations that reach the bottom of the loop; every "continue" above it is
  // invisible. That is how loop_total can read 2 ms while the published pose rate shows 100 ms
  // holes. These counters attribute each hole to the branch that produced it, and gIterMax catches
  // a hole that is in none of them (i.e. the thread blocked somewhere nothing here measures).
  auto gapLastPub   = std::chrono::steady_clock::now();
  auto gPrevIter    = gapLastPub;
  long gIters = 0, gNoData = 0, gCurXfer = 0, gWaitBranch = 0, gResetFail = 0;
  double gWaitMs = 0.0, gWaitMax = 0.0, gKbMax = 0.0, gParamMax = 0.0,
         gLockMax = 0.0, gIterMax = 0.0;
  auto gapReset = [&]() {
    gIters = gNoData = gCurXfer = gWaitBranch = gResetFail = 0;
    gWaitMs = gWaitMax = gKbMax = gParamMax = gLockMax = gIterMax = 0.0;
  };
  auto msSince = [](const std::chrono::steady_clock::time_point& t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };

  ros::Rate r(tracking_rate_hz_);
  while (ros::ok() && !stopping_)
  {
    auto t_loop_start = std::chrono::steady_clock::now();
    if (started)
    {
      ++gIters;
      gIterMax = std::max(gIterMax,
        std::chrono::duration<double, std::milli>(t_loop_start - gPrevIter).count());
    }
    gPrevIter = t_loop_start;

    // 1) If not started yet, block here until 'g' (start) or 's' (quit).
    if (!started)
    {
      if (kbhit())
      {
        char c = getch();
        if (c == 'g' || c == 'G')
        {
          ROS_INFO("Key 'g' pressed. Starting loop.");
          started = true;
        }
        else if (c == 's')
        {
          ROS_INFO("Key 's' pressed before start. Exiting loop.");
          break;
        }
      }
      r.sleep();   // avoid busy-wait
      continue;
    }

    // 2) After started: only check for 's' to stop.
    const auto t_kb0 = std::chrono::steady_clock::now();
    const int kbResult = kbhit();
    gKbMax = std::max(gKbMax, msSince(t_kb0));
    if (kbResult)
    {
      char c = getch();
      if (c == 's')
      {
        ROS_INFO("Key 's' pressed. Exiting loop.");
        break;
      }
    }

    // Keep idling until both a reference map and a EDF response are available.
    if (refPCMap_.size() < 1 || EDF_history_.size() < 1)
    {
      ++gNoData;
      continue;
    }

    // getParamCached: no XMLRPC round-trip to the master per iteration (updates are pushed).
    const auto t_param0 = std::chrono::steady_clock::now();
    nh_.getParamCached("/EDFT_SYSTEM_STATUS", EDFT_System_Status_);
    gParamMax = std::max(gParamMax, msSince(t_param0));
    if (EDFT_System_Status_ == "TERMINATE")
    {
      LOG(INFO) << "The tracking node is terminated manually...";
      break;
    }

    // Data transfer (if the mapping node has published a refPC).
    double lock_ms = 0.0, transfer_ms = 0.0;
    {
      const auto t_lock_req = std::chrono::steady_clock::now();
      std::unique_lock<std::mutex> lock(data_mutex_);
      const auto t_locked = std::chrono::steady_clock::now();
      lock_ms = std::chrono::duration<double, std::milli>(t_locked - t_lock_req).count();
      gLockMax = std::max(gLockMax, lock_ms);

      // Hand a finished background render over to the tracker. Done here, with data_mutex_ held and
      // before refDataTransferring(), so the reference cloud is never swapped while it is in use.
      commitRender();

      if (ref_.t_.toSec() < refPCMap_.rbegin()->first.toSec())   // new reference map arrived
      {
        refDataTransferring();
      }

      if (cur_.t_.toSec() < EDF_history_.rbegin()->first.toSec())  // new observation arrived
      {
        if (ref_.t_.toSec() > EDF_history_.rbegin()->first.toSec())
        {
          LOG(INFO) << "The edf_response observation should be obtained after the reference frame";
          exit(-1);
        }
        if (!curDataTransferring())
        {
          ++gCurXfer;
          continue;
        }
      }
      else
      {
        // No new EDF response yet: sleep until edfResponseCallback signals one, instead of
        // busy-spinning on the mutex (which also starves the callback threads).
        ++gWaitBranch;
        const auto t_w0 = std::chrono::steady_clock::now();
        // With a predicate, so a notify that arrived while this thread was busy elsewhere (and was
        // therefore not delivered to anyone) cannot cost a full 10 ms timeout.
        const ros::Time waitedFrom = cur_.t_;
        edfCv_.wait_for(lock, std::chrono::milliseconds(10), [this, waitedFrom] {
          return !EDF_history_.empty() && EDF_history_.rbegin()->first > waitedFrom;
        });
        const double waited = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_w0).count();
        gWaitMs += waited;
        gWaitMax = std::max(gWaitMax, waited);
        continue;
      }
      transfer_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_locked).count();
    }
    perf_lock.add(lock_ms);
    perf_transfer.add(transfer_ms);

    // Create new regProblem.
    const auto t_reset_start = std::chrono::steady_clock::now();
    const bool resetOk = rpSolver_.resetRegProblem(&ref_, &cur_);
    perf_reset.add(std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t_reset_start).count());
    if (resetOk)
    {
      if (ets_ == IDLE)
        ets_ = WORKING;
      if (EDFT_System_Status_ != "WORKING")
        nh_.setParam("/EDFT_SYSTEM_STATUS", "WORKING");

      if (rpType_ == REG_NUMERICAL)
        rpSolver_.solve_numerical();

      auto t_solve_start = std::chrono::steady_clock::now();
      if (rpType_ == REG_ANALYTICAL)
        rpSolver_.solve_analytical();
      auto t_solve_end = std::chrono::steady_clock::now();
      perf_solve.add(std::chrono::duration<double, std::milli>(t_solve_end - t_solve_start).count());

      T_world_prev_ = T_world_cur_;                       // t-2
      T_world_cur_  = cur_.tr_.getTransformationMatrix(); // t-1
      bHasPrevPose_ = true;

      const auto t_pub_start = std::chrono::steady_clock::now();
      publishPose(cur_.t_, cur_.tr_);
      perf_publish.add(std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pub_start).count());

      // Attribute any hole between consecutive poses to the branch that caused it. 20 ms is about
      // four EDF response periods at 190 Hz, so a report means at least three frames were lost.
      {
        const auto nowPub = std::chrono::steady_clock::now();
        const double gap =
          std::chrono::duration<double, std::milli>(nowPub - gapLastPub).count();
        if (gap > 20.0)
        {
          const unsigned long edfCb = g_edfCbCount.exchange(0, std::memory_order_relaxed);
          const double edfCbGapMax =
            g_edfCbGapMaxNs.exchange(0, std::memory_order_relaxed) / 1e6;
          const double edfCbBodyMax =
            g_edfCbBodyMaxNs.exchange(0, std::memory_order_relaxed) / 1e6;
          // How far ahead of the pose just published the newest buffered EDF response is. Reading
          // these needs the lock; a gap report is rare and this is a couple of loads.
          size_t histSize = 0;
          double newestMinusCurMs = 0.0;
          {
            std::lock_guard<std::mutex> lk(data_mutex_);
            histSize = EDF_history_.size();
            if (!EDF_history_.empty())
              newestMinusCurMs =
                (EDF_history_.rbegin()->first.toSec() - cur_.t_.toSec()) * 1e3;
          }
          LOG(WARNING) << "[GAP] " << gap << " ms since last pose over " << gIters
                       << " iters: noData=" << gNoData << " curXfer=" << gCurXfer
                       << " waitBranch=" << gWaitBranch << " resetFail=" << gResetFail
                       << " | cv_wait total=" << gWaitMs << " max=" << gWaitMax
                       << " | EDF callbacks=" << edfCb << " arrival_gap_max=" << edfCbGapMax
                       << " body_max=" << edfCbBodyMax
                       << " dup_stamp=" << g_edfDupCount.exchange(0, std::memory_order_relaxed)
                       << " not_newer=" << g_edfOlderCount.exchange(0, std::memory_order_relaxed)
                       << " hist=" << histSize
                       << " newest-cur=" << newestMinusCurMs << " ms"
                       << " | kbhit_max=" << gKbMax << " param_max=" << gParamMax
                       << " lock_max=" << gLockMax << " iter_gap_max=" << gIterMax << " ms";
        }
        gapLastPub = nowPub;
        gapReset();
      }

      if (bSaveTrajectory_)
      {
        lTimestamp_.push_back(cur_.t_);
        lPose_.push_back(cur_.tr_.getTransformationMatrix());
      }

      // Periodic re-render: rebuild the reference edge point cloud at the current pose.
      // The new cloud is picked up by refDataTransferring() at the next iteration.
      if (rerenderEveryN_ > 0 && ++framesSinceRender_ >= rerenderEveryN_)
      {
        const auto t_rr = std::chrono::steady_clock::now();
        requestRerender(cur_.tr_.getTransformationMatrix());   // returns immediately
        perf_rerender.add(std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_rr).count());
        framesSinceRender_ = 0;
      }
    }
    else
    {
      ++gResetFail;
      if (EDFT_System_Status_ != "INITIALIZATION")   // setParam is an XMLRPC call; only on change
        nh_.setParam("/EDFT_SYSTEM_STATUS", "INITIALIZATION");
      ets_ = IDLE;
    }

    auto t_loop_end = std::chrono::steady_clock::now();
    perf_loop.add(std::chrono::duration<double, std::milli>(t_loop_end - t_loop_start).count());

    if (printPerf_ && ++perf_frame_counter % 10 == 0)
    {
      perf_lock.report();
      perf_transfer.report();
      perf_reset.report();
      perf_solve.report();
      perf_publish.report();
      perf_rerender.report();
      perf_loop.report();
    }
  }  // while

  if (bSaveTrajectory_)
  {
    struct stat st;
    if (stat(resultPath_.c_str(), &st) == -1)   // no such dir, create one
    {
      LOG(INFO) << "There is no such directory: " << resultPath_;
      _mkdir(resultPath_.c_str());
      LOG(INFO) << "The directory has been created!!!";
    }
    std::string dir = resultPath_;
    if (!dir.empty() && dir.back() != '/')
      dir += '/';
    saveTrajectory(dir + "result.txt");
  }
}

// Transfer the depth map data to ref_. The data source is refPCMap_; tr is set to identity.
bool ObjectTracker::refDataTransferring()
{
  ref_.t_ = refPCMap_.rbegin()->first;

  nh_.getParamCached("/EDFT_SYSTEM_STATUS", EDFT_System_Status_);
  if (EDFT_System_Status_ == "INITIALIZATION" && ets_ == IDLE)
    ref_.tr_.setIdentity();

  size_t numPoint = refPCMap_.rbegin()->second->size();
  ref_.vPointXYZPtr_.clear();
  ref_.vPointXYZPtr_.reserve(numPoint);
  auto it     = refPCMap_.rbegin()->second->begin();
  auto it_end = refPCMap_.rbegin()->second->end();
  while (it != it_end)
  {
    ref_.vPointXYZPtr_.push_back(it.base());   // copy the pointer of the pointXYZ
    it++;
  }
  return true;
}

bool ObjectTracker::curDataTransferring()
{
  auto EDF_it = EDF_history_.rbegin();

  // EDF_history may not be updated before the tracking loop runs the data transfer.
  if (cur_.t_ == EDF_it->first)
    return false;
  cur_.t_ = EDF_it->first;
  cur_.pEdfObs_ = &EDF_it->second;

  nh_.getParamCached("/EDFT_SYSTEM_STATUS", EDFT_System_Status_);
  if (EDFT_System_Status_ == "INITIALIZATION" && ets_ == IDLE)
  {
    cur_.tr_ = ref_.tr_;
  }
  if (EDFT_System_Status_ == "WORKING" ||
      (EDFT_System_Status_ == "INITIALIZATION" && ets_ == WORKING))
  {
    if (bHasPrevPose_)
    {
      // Constant-velocity motion prediction.
      Eigen::Matrix4d T_delta   = T_world_prev_.inverse() * T_world_cur_;
      Eigen::Matrix4d T_predict = T_world_cur_ * T_delta;
      cur_.tr_ = Transformation(T_predict);
    }
    else
    {
      cur_.tr_ = Transformation(T_world_cur_);
    }
  }

  cur_.numEventsSinceLastObs_ =
    g_eventsSinceLastObs.exchange(0, std::memory_order_relaxed) + 1;
  return true;
}

void ObjectTracker::eventsCallback(const dvs_msgs::EventArray::ConstPtr &msg)
{
  g_eventsSinceLastObs.fetch_add(msg->events.size(), std::memory_order_relaxed);
}

void ObjectTracker::edfResponseCallback(
  const sensor_msgs::ImageConstPtr &edf_response)
{
  // Record when this callback actually runs, so a hole in the published pose stream can be blamed
  // on (or cleared of) the node failing to receive EDF responses. See g_edfCbCount above.
  const auto edfCbEntry = std::chrono::steady_clock::now();
  {
    const long long nowNs = edfCbEntry.time_since_epoch().count();
    const long long prevNs = g_edfLastArrivalNs.exchange(nowNs, std::memory_order_relaxed);
    if (prevNs != 0)
    {
      const long long gapNs = nowNs - prevNs;
      long long prevMax = g_edfCbGapMaxNs.load(std::memory_order_relaxed);
      while (gapNs > prevMax &&
             !g_edfCbGapMaxNs.compare_exchange_weak(prevMax, gapNs, std::memory_order_relaxed))
      {
      }
    }
    g_edfCbCount.fetch_add(1, std::memory_order_relaxed);
  }

  // Image copies and visualisation are done OUTSIDE data_mutex_, so the tracking loop is not
  // blocked while this callback runs at the EDF response rate.
  // Monocular: both subscribers are the same topic, so one copy serves as left and right.
  cv_bridge::CvImagePtr cv_ptr_left;
  try
  {
    cv_ptr_left = cv_bridge::toCvCopy(edf_response, sensor_msgs::image_encodings::MONO8);
  }
  catch (cv_bridge::Exception& e)
  {
    ROS_ERROR("cv_bridge exception: %s", e.what());
    return;
  }

  if (edfImagePub_.getNumSubscribers())
  {
    cv::Mat edf;
    cv::bitwise_not(cv_ptr_left->image, edf);
    edfImagePub_.publish(cv_bridge::CvImage(edf_response->header, "mono8", edf).toImageMsg());
  }

  // Inverted EDF response masked by the rendered edges (EDF point set view), only when watched.
  if (EDF_PS_pub_.getNumSubscribers() > 0)
  {
    cv::Mat edgesNow;
    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      edgesNow = edges;   // shallow copy; commitRender() swaps in a new buffer, never edits in place
    }
    if (!edgesNow.empty())
    {
      cv::Mat B;
      cv::bitwise_not(cv_ptr_left->image, B);   // B = 255 - A
      B.setTo(0, edgesNow > thres);
      EDF_PS_pub_.publish(cv_bridge::CvImage(edf_response->header,
                                             sensor_msgs::image_encodings::MONO8, B).toImageMsg());
    }
  }

  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    // Push back the most current EDF.
    ros::Time t_new_ts = edf_response->header.stamp;
    // bConvertToEigen = false: tracking reads the image directly (RegProblemLM::computeEdfCostImage),
    // so skip the two full-resolution Eigen copies per EDF response.
    const bool notNewer = !EDF_history_.empty() && !(t_new_ts > EDF_history_.rbegin()->first);
    const auto ins = EDF_history_.emplace(
      t_new_ts, EdfObservation{cv_ptr_left});
    if (!ins.second)
      g_edfDupCount.fetch_add(1, std::memory_order_relaxed);
    if (notNewer)
      g_edfOlderCount.fetch_add(1, std::memory_order_relaxed);

    // Keep EDF_history_ size bounded.
    while (EDF_history_.size() > EDF_HISTORY_LENGTH_)
      EDF_history_.erase(EDF_history_.begin());

    // Notify with the lock still held. Notifying after releasing it leaves a window in which the
    // tracking loop can take the lock, see this EDF response, process it, come back, find nothing
    // newer and start waiting -- after the notify has already been issued and lost.
    edfCv_.notify_one();
  }

  {
    const long long bodyNs =
      (std::chrono::steady_clock::now() - edfCbEntry).count();
    long long prevMax = g_edfCbBodyMaxNs.load(std::memory_order_relaxed);
    while (bodyNs > prevMax &&
           !g_edfCbBodyMaxNs.compare_exchange_weak(prevMax, bodyNs, std::memory_order_relaxed))
    {
    }
  }
}

void ObjectTracker::refreshDepth(const cv::Mat& edge, const cv::Mat& depth,
                                 const Eigen::Matrix4d& T_world_ref,
                                 pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud, cv::Mat& visImg)
{
  cv::cvtColor(edge, visImg, CV_GRAY2BGR);

  cloud.reset(new pcl::PointCloud<pcl::PointXYZI>());
  cloud->header.frame_id = world_frame_id_;
  cloud->reserve(5000);

  const Eigen::Matrix3d R_world_ref = T_world_ref.block<3, 3>(0, 0);
  const Eigen::Vector3d t_world_ref = T_world_ref.block<3, 1>(0, 3);

  for (int i = 0; i < edge.rows; i++)
  {
    const uchar* erow = edge.ptr<uchar>(i);
    for (int j = 0; j < edge.cols; j++)
    {
      if (erow[j] > thres)
      {
        double z = depth.at<double>(i, j);

        // If this pixel has no valid depth, search a small neighborhood.
        if (z == -1.0)
        {
          bool found = false;
          for (int di = -3; di <= 3 && !found; ++di)
          {
            for (int dj = -3; dj <= 3 && !found; ++dj)
            {
              int ni = i + di;
              int nj = j + dj;
              if (ni >= 0 && ni < depth.rows && nj >= 0 && nj < depth.cols)
              {
                double neighbor_z = depth.at<double>(ni, nj);
                if (neighbor_z > 0)
                {
                  z = neighbor_z;
                  found = true;
                }
              }
            }
          }
        }

        visualizor_.DrawPoint(abs(erow[j]), 255, 40, Eigen::Vector2d(j, i), visImg);
        Eigen::Vector3d p_world;
        Eigen::Vector2d p_cam(j, i);
        cam2WorldP(renderP_, p_cam, 1.0 / z, p_world);
        p_world = R_world_ref * p_world + t_world_ref;

        pcl::PointXYZI tpc = pcl::PointXYZI(0.0);
        tpc.x = p_world(0);
        tpc.y = p_world(1);
        tpc.z = p_world(2);
        tpc.intensity = (abs(erow[j]) - thres) / (255.0 - thres);
        cloud->push_back(tpc);
      }
    }
  }

}

void ObjectTracker::stampedPoseCallback(const geometry_msgs::PoseStampedConstPtr &msg)
{
  std::lock_guard<std::mutex> lock(data_mutex_);
  tf::Transform tf(
    tf::Quaternion(msg->pose.orientation.x, msg->pose.orientation.y,
                   msg->pose.orientation.z, msg->pose.orientation.w),
    tf::Vector3(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z));
  tf::StampedTransform st(tf, msg->header.stamp, msg->header.frame_id, dvs_frame_id_.c_str());
  // Broadcast the tf so nav_path messages can find the fixed frame "map".
  static tf::TransformBroadcaster br;
  br.sendTransform(st);
}

void ObjectTracker::publishPose(const ros::Time &t, Transformation &tr)
{
  geometry_msgs::PoseStampedPtr ps_ptr(new geometry_msgs::PoseStamped());
  ps_ptr->header.stamp = t;
  ps_ptr->header.frame_id = world_frame_id_;
  ps_ptr->pose.position.x = tr.getPosition()(0);
  ps_ptr->pose.position.y = tr.getPosition()(1);
  ps_ptr->pose.position.z = tr.getPosition()(2);
  ps_ptr->pose.orientation.x = tr.getRotation().x();
  ps_ptr->pose.orientation.y = tr.getRotation().y();
  ps_ptr->pose.orientation.z = tr.getRotation().z();
  ps_ptr->pose.orientation.w = tr.getRotation().w();
  pose_pub_.publish(ps_ptr);
}

void ObjectTracker::saveTrajectory(const std::string &resultDir)
{
  LOG(INFO) << "Saving trajectory to " << resultDir << " ......";

  std::ofstream f;
  f.open(resultDir.c_str(), std::ofstream::out);
  if (!f.is_open())
  {
    LOG(INFO) << "File at " << resultDir << " is not opened, save trajectory failed.";
    return;
  }
  f << std::fixed;

  size_t num_to_save = std::min(lPose_.size(), lTimestamp_.size());
  auto result_it = lPose_.begin();
  auto ts_it = lTimestamp_.begin();

  for (size_t i = 0; i < num_to_save; ++i, ++result_it, ++ts_it)
  {
    Eigen::Matrix3d Rwc_result = result_it->block<3, 3>(0, 0);
    Eigen::Vector3d twc_result = result_it->block<3, 1>(0, 3);
    Eigen::Quaterniond q(Rwc_result);
    f << *ts_it << " " << std::setprecision(9)
      << twc_result.transpose() << " "
      << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
  }
  f.close();
  if (!f) { ROS_ERROR_STREAM("Failed writing trajectory to " << resultDir); return; }
  LOG(INFO) << "Saving trajectory to " << resultDir << ". Done !!!!!!.";
}

Eigen::Matrix4d ObjectTracker::toHomogeneousMatrix(const double *s)
{
  Eigen::Matrix4d mat = Eigen::Matrix4d::Identity();

  const double a = s[6];   // qw
  const double b = s[3];   // qx
  const double c = s[4];   // qy
  const double d = s[5];   // qz

  mat(0, 0) = a * a + b * b - c * c - d * d;
  mat(0, 1) = 2 * b * c - 2 * a * d;
  mat(0, 2) = 2 * a * c + 2 * b * d;

  mat(1, 0) = 2 * a * d + 2 * b * c;
  mat(1, 1) = a * a - b * b + c * c - d * d;
  mat(1, 2) = 2 * c * d - 2 * a * b;

  mat(2, 0) = 2 * b * d - 2 * a * c;
  mat(2, 1) = 2 * a * b + 2 * c * d;
  mat(2, 2) = a * a - b * b - c * c + d * d;

  mat(0, 3) = s[0];
  mat(1, 3) = s[1];
  mat(2, 3) = s[2];
  return mat;
}

// The render happens at start-up (before any viewer is up) and then only every N frames, so a
// one-shot publish is easy to miss. Re-send the latest images while there are subscribers.
void ObjectTracker::vizTimerCallback(const ros::WallTimerEvent&)
{
  cv::Mat brightness, pointSet;
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    brightness = lastBrightnessImg_;
    pointSet = lastPointSetImg_;
  }
  std_msgs::Header header;
  header.stamp = ros::Time::now();
  if (!brightness.empty() && brightness_pub_.getNumSubscribers() > 0)
    brightness_pub_.publish(cv_bridge::CvImage(header, "mono8", brightness).toImageMsg());
  if (!pointSet.empty() && pointSet_pub_.getNumSubscribers() > 0)
    pointSet_pub_.publish(cv_bridge::CvImage(header, "bgr8", pointSet).toImageMsg());
}

/******************** Renderer (CPU z-buffer + k1 distortion) ********************/

bool ObjectTracker::initRenderer()
{
  const int W = cam_omni.width, H = cam_omni.height;
  const double fx = cam_omni.px, fy = cam_omni.py, cx = cam_omni.u0, cy = cam_omni.v0;

  // 1. Intrinsics sanity check (camera_omni.cpp reads [fx, cx, fy, cy, xi]).
  ROS_INFO("[Renderer] intrinsics fx=%.3f fy=%.3f cx=%.3f cy=%.3f xi=%.3f  (%dx%d)",
           fx, fy, cx, cy, cam_omni.xi, W, H);
  const bool plausible = fx > 100.0 && fy > 100.0 && std::abs(fx / fy - 1.0) < 0.30 &&
                         cx > 0.25 * W && cx < 0.75 * W && cy > 0.25 * H && cy < 0.75 * H;
  if (!plausible)
  {
    ROS_FATAL("[Renderer] intrinsics look wrong, check %s", camIntrinsicPath_.c_str());
    return false;
  }
  if (std::abs(cam_omni.xi) > 1e-9)
  {
    ROS_FATAL("[Renderer] xi=%g but the renderer is pinhole + k1; only xi=0 is supported.", cam_omni.xi);
    return false;
  }

  // 2. Mesh.
  if (meshPath_.empty())
  {
    ROS_FATAL("[Renderer] A textured OBJ or colored XYZ PLY model path is required.");
    return false;
  }
  if (meshPath_.size() >= 4 && meshPath_.substr(meshPath_.size() - 4) == ".ply")
  {
    pcl::PCLPointCloud2 input;
    if (pcl::io::loadPLYFile(meshPath_, input) < 0 ||
        (pcl::getFieldIndex(input, "rgb") < 0 && pcl::getFieldIndex(input, "rgba") < 0))
    {
      ROS_FATAL_STREAM("Expected a colored XYZ PLY model at " << meshPath_);
      return false;
    }
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr points(new pcl::PointCloud<pcl::PointXYZRGB>);
    pcl::fromPCLPointCloud2(input, *points);
    pcl::VoxelGrid<pcl::PointXYZRGB> grid;
    grid.setInputCloud(points);
    grid.setLeafSize(0.0004f, 0.0004f, 0.0004f);
    grid.filter(modelPoints_);
    if (modelPoints_.empty() || edgeMode_ != "canny")
    {
      ROS_FATAL("PLY requires nonempty colored points and EDGE_MODE=canny");
      return false;
    }
    ROS_INFO_STREAM("Loaded colored PLY with " << modelPoints_.size() << " render points");
  }
  else if (!loadObjMesh(meshPath_))
    return false;

  // 3. Distortion map; this also decides the canvas padding.
  if (!buildDistortMap())
    return false;
  renderW_ = W + 2 * padX_;
  renderH_ = H + 2 * padY_;

  if (edgeMode_ != "geometric" && edgeMode_ != "canny")
  {
    ROS_WARN("[Renderer] unknown EDGE_MODE '%s', falling back to 'canny'.", edgeMode_.c_str());
    edgeMode_ = "canny";
  }
  ROS_INFO("[Renderer] EDGE_MODE = %s, CREASE_ANGLE_DEG = %.1f, RERENDER_EVERY_N_FRAMES = %d",
           edgeMode_.c_str(), creaseAngleDeg_, rerenderEveryN_);

  return true;
}

static std::string trimLine(const std::string& l)
{
  const auto b = l.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return std::string();
  const auto e = l.find_last_not_of(" \t\r\n");
  return l.substr(b, e - b + 1);
}

static std::string dirOf(const std::string& path)
{
  const auto p = path.find_last_of('/');
  return p == std::string::npos ? std::string("./") : path.substr(0, p + 1);
}

void ObjectTracker::loadMtl(const std::string& path)
{
  std::ifstream f(path);
  if (!f.is_open())
  {
    ROS_WARN("[Renderer] cannot open material file %s, rendering untextured", path.c_str());
    return;
  }
  const std::string dir = dirOf(path);
  Material* cur = nullptr;
  std::string line;
  while (std::getline(f, line))
  {
    line = trimLine(line);
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string key;
    ss >> key;
    if (key == "newmtl")
    {
      Material m;
      m.name = trimLine(line.substr(6));
      materials_.push_back(m);
      cur = &materials_.back();
    }
    else if (cur && key == "Kd")
    {
      double r = 1, g = 1, b = 1;
      ss >> r >> g >> b;
      cur->kdGray = 255.0 * (0.299 * r + 0.587 * g + 0.114 * b);
    }
    else if (cur && key == "map_Kd")
    {
      std::string tok, file;
      while (ss >> tok) file = tok;                 // last token is the file (skips -s/-o options)
      std::replace(file.begin(), file.end(), '\\', '/');
      const std::string full = (!file.empty() && file[0] == '/') ? file : dir + file;
      cur->tex = cv::imread(full, cv::IMREAD_GRAYSCALE);
      if (cur->tex.empty())
        ROS_WARN("[Renderer] material '%s': cannot read texture %s", cur->name.c_str(), full.c_str());
      else
        ROS_INFO("[Renderer] material '%s': texture %s (%dx%d)", cur->name.c_str(), full.c_str(),
                 cur->tex.cols, cur->tex.rows);
    }
  }
}

bool ObjectTracker::loadObjMesh(const std::string& path)
{
  std::ifstream f(path);
  if (!f.is_open())
  {
    ROS_FATAL("[Renderer] cannot open mesh %s", path.c_str());
    return false;
  }

  struct RawFace { std::vector<long> v, vt; size_t nV, nVT; int mat; };
  std::vector<Eigen::Vector3d> V;
  std::vector<Eigen::Vector2d> VT;
  std::vector<RawFace> faces;
  std::map<std::string, int> matIndex;
  int curMat = -1;
  materials_.clear();

  std::string line;
  try
  {
    while (std::getline(f, line))
    {
      line = trimLine(line);
      if (line.size() < 2 || line[0] == '#') continue;
      std::istringstream ss(line);
      std::string key;
      ss >> key;
      if (key == "v")
      {
        double x, y, z;
        if (ss >> x >> y >> z) V.emplace_back(x, y, z);
      }
      else if (key == "vt")
      {
        double u = 0, w = 0;
        if (ss >> u >> w) VT.emplace_back(u, w);
      }
      else if (key == "f")
      {
        RawFace rf;
        rf.nV = V.size(); rf.nVT = VT.size(); rf.mat = curMat;
        std::string tok;
        while (ss >> tok)
        {
          const auto s1 = tok.find('/');
          rf.v.push_back(std::stol(tok.substr(0, s1)));
          long t = 0;
          if (s1 != std::string::npos)
          {
            const auto s2 = tok.find('/', s1 + 1);
            const std::string vts = tok.substr(s1 + 1, s2 == std::string::npos ? std::string::npos : s2 - s1 - 1);
            if (!vts.empty()) t = std::stol(vts);
          }
          rf.vt.push_back(t);                        // 0 = no texture coordinate
        }
        if (rf.v.size() >= 3) faces.push_back(rf);
      }
      else if (key == "mtllib")
      {
        const size_t before = materials_.size();
        loadMtl(dirOf(path) + trimLine(line.substr(6)));
        for (size_t k = before; k < materials_.size(); ++k) matIndex[materials_[k].name] = static_cast<int>(k);
      }
      else if (key == "usemtl")
      {
        const auto it = matIndex.find(trimLine(line.substr(6)));
        curMat = (it == matIndex.end()) ? -1 : it->second;
      }
    }
  }
  catch (const std::exception& e)
  {
    ROS_FATAL("[Renderer] failed to parse %s: %s", path.c_str(), e.what());
    return false;
  }

  meshTris_.clear();
  meshTris_.reserve(faces.size() * 2);
  size_t bad = 0, textured = 0;
  for (const RawFace& rf : faces)
  {
    std::vector<long> r, rt;
    bool ok = true, uvOk = true;
    for (size_t q = 0; q < rf.v.size(); ++q)
    {
      long i = rf.v[q] < 0 ? static_cast<long>(rf.nV) + rf.v[q] : rf.v[q] - 1;   // OBJ: 1-based, negative = relative
      ok = ok && i >= 0 && i < static_cast<long>(V.size());
      r.push_back(i);
      long t = rf.vt[q];
      if (t == 0) { uvOk = false; rt.push_back(-1); continue; }
      t = t < 0 ? static_cast<long>(rf.nVT) + t : t - 1;
      uvOk = uvOk && t >= 0 && t < static_cast<long>(VT.size());
      rt.push_back(t);
    }
    if (!ok) { ++bad; continue; }

    for (size_t k = 1; k + 1 < r.size(); ++k)       // fan triangulation
    {
      MeshTri t;
      const size_t idx[3] = {0, k, k + 1};
      for (int m = 0; m < 3; ++m)
      {
        t.v[m] = V[r[idx[m]]];
        if (uvOk) t.uv[m] = VT[rt[idx[m]]];
      }
      Eigen::Vector3d n = (t.v[1] - t.v[0]).cross(t.v[2] - t.v[0]);
      if (n.norm() < 1e-15) continue;               // degenerate
      t.n = n.normalized();
      t.hasUV = uvOk;
      t.mat = rf.mat;
      if (uvOk && t.mat >= 0 && !materials_[t.mat].tex.empty()) ++textured;
      meshTris_.push_back(t);
    }
  }

  if (meshTris_.empty())
  {
    ROS_FATAL("[Renderer] no triangles loaded from %s", path.c_str());
    return false;
  }

  Eigen::Vector3d mn = V[0], mx = V[0];
  for (const auto& v : V) { mn = mn.cwiseMin(v); mx = mx.cwiseMax(v); }
  Eigen::Vector3d ext = mx - mn;
  ROS_INFO("[Renderer] mesh %s: %zu vertices, %zu triangles (%zu textured, %zu bad faces), %zu materials",
           path.c_str(), V.size(), meshTris_.size(), textured, bad, materials_.size());
  ROS_INFO("[Renderer] mesh extent = %.4f x %.4f x %.4f  metres",
           ext.x(), ext.y(), ext.z());
  return true;
}

bool ObjectTracker::buildDistortMap()
{
  const int W = cam_omni.width, H = cam_omni.height;
  const double fx = cam_omni.px, fy = cam_omni.py, cx = cam_omni.u0, cy = cam_omni.v0;
  const double k1 = cam_omni.k[0];
  for (int i = 1; i < 5; ++i)
    if (std::abs(cam_omni.k[i]) > 1e-12)
      ROS_WARN("[Renderer] k[%d]=%g ignored: only radial k1 is modelled",
               i, cam_omni.k[i]);

  distMapX_.create(H, W, CV_32F);
  distMapY_.create(H, W, CV_32F);
  double minX = 0, maxX = W - 1, minY = 0, maxY = H - 1;

  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u)
    {
      const double xd = (u - cx) / fx, yd = (v - cy) / fy;
      const double rd = std::sqrt(xd * xd + yd * yd);
      // Solve ru + k1*ru^3 = rd. Starting at ru = rd, Newton converges monotonically.
      double ru = rd;
      for (int it = 0; it < 30; ++it)
      {
        const double f  = ru + k1 * ru * ru * ru - rd;
        const double df = 1.0 + 3.0 * k1 * ru * ru;
        if (df < 1e-6)
        {
          ROS_FATAL("[Renderer] k1=%g is not invertible at pixel (%d,%d)", k1, u, v);
          return false;
        }
        ru -= f / df;
        if (std::abs(f) < 1e-12)
          break;
      }
      const double s  = (rd > 1e-12) ? ru / rd : 1.0;
      const double us = cx + fx * xd * s;
      const double vs = cy + fy * yd * s;
      distMapX_.at<float>(v, u) = static_cast<float>(us);
      distMapY_.at<float>(v, u) = static_cast<float>(vs);
      minX = std::min(minX, us); maxX = std::max(maxX, us);
      minY = std::min(minY, vs); maxY = std::max(maxY, vs);
    }

  padX_ = static_cast<int>(std::ceil(std::max(0.0, std::max(-minX, maxX - (W - 1))))) + 2;
  padY_ = static_cast<int>(std::ceil(std::max(0.0, std::max(-minY, maxY - (H - 1))))) + 2;
  distMapX_ += static_cast<float>(padX_);
  distMapY_ += static_cast<float>(padY_);
  ROS_INFO("[Renderer] k1=%.4f -> render canvas %dx%d (pad %d, %d)",
           k1, W + 2 * padX_, H + 2 * padY_, padX_, padY_);
  return true;
}

// CPU z-buffer of the mesh on the padded pinhole canvas. depth: CV_64F metric z, -1 = background
// (the convention refreshDepth() expects). faceId: CV_32F triangle index, -1 = background.
void ObjectTracker::rasterizeDepth(const Eigen::Matrix4d& cMo, cv::Mat& depth, cv::Mat& faceId) const
{
  depth.create(renderH_, renderW_, CV_64FC1);
  depth.setTo(-1.0);
  faceId.create(renderH_, renderW_, CV_32FC1);
  faceId.setTo(-1.0f);

  const Eigen::Matrix3d R = cMo.block<3, 3>(0, 0);
  const Eigen::Vector3d t = cMo.block<3, 1>(0, 3);
  const double fx = cam_omni.px, fy = cam_omni.py;
  const double cx = cam_omni.u0 + padX_, cy = cam_omni.v0 + padY_;
  const double znear = std::max(1e-3, static_cast<double>(cam_omni.clip_near));

  for (size_t k = 0; k < meshTris_.size(); ++k)
  {
    double u[3], v[3], iz[3];
    bool inFront = true;
    for (int m = 0; m < 3; ++m)
    {
      const Eigen::Vector3d p = R * meshTris_[k].v[m] + t;
      if (p.z() < znear) { inFront = false; break; }
      iz[m] = 1.0 / p.z();
      u[m] = fx * p.x() * iz[m] + cx;
      v[m] = fy * p.y() * iz[m] + cy;
    }
    if (!inFront)
      continue;

    const double area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]);
    if (std::abs(area) < 1e-12)
      continue;

    const int x0 = std::max(0, static_cast<int>(std::floor(std::min({u[0], u[1], u[2]}))));
    const int x1 = std::min(renderW_ - 1, static_cast<int>(std::ceil(std::max({u[0], u[1], u[2]}))));
    const int y0 = std::max(0, static_cast<int>(std::floor(std::min({v[0], v[1], v[2]}))));
    const int y1 = std::min(renderH_ - 1, static_cast<int>(std::ceil(std::max({v[0], v[1], v[2]}))));

    for (int y = y0; y <= y1; ++y)
    {
      double* dRow = depth.ptr<double>(y);
      float*  fRow = faceId.ptr<float>(y);
      for (int x = x0; x <= x1; ++x)
      {
        const double w0 = ((u[1] - x) * (v[2] - y) - (u[2] - x) * (v[1] - y)) / area;
        const double w1 = ((u[2] - x) * (v[0] - y) - (u[0] - x) * (v[2] - y)) / area;
        const double w2 = 1.0 - w0 - w1;
        if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9)
          continue;
        const double z = 1.0 / (w0 * iz[0] + w1 * iz[1] + w2 * iz[2]);   // perspective-correct
        if (dRow[x] < 0.0 || z < dRow[x])
        {
          dRow[x] = z;
          fRow[x] = static_cast<float>(k);
        }
      }
    }
  }
}

void ObjectTracker::shadeImage(const Eigen::Matrix4d& cMo, const cv::Mat& faceId, cv::Mat& gray) const
{
  gray = cv::Mat::zeros(faceId.size(), CV_8UC1);

  const Eigen::Matrix3d R = cMo.block<3, 3>(0, 0);
  const Eigen::Vector3d t = cMo.block<3, 1>(0, 3);
  const double fx = cam_omni.px, fy = cam_omni.py;
  const double cx = cam_omni.u0 + padX_, cy = cam_omni.v0 + padY_;

  auto sample = [](const cv::Mat& tex, double u, double v) -> double
  {
    u -= std::floor(u);                               // GL_REPEAT
    v -= std::floor(v);
    const double px = u * (tex.cols - 1), py = (1.0 - v) * (tex.rows - 1);   // OBJ v=0 is the bottom row
    const int x0 = static_cast<int>(px), y0 = static_cast<int>(py);
    const int x1 = std::min(x0 + 1, tex.cols - 1), y1 = std::min(y0 + 1, tex.rows - 1);
    const double ax = px - x0, ay = py - y0;
    const double a = tex.at<uchar>(y0, x0), b = tex.at<uchar>(y0, x1);
    const double c = tex.at<uchar>(y1, x0), d = tex.at<uchar>(y1, x1);
    return (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay;
  };

  for (int y = 0; y < faceId.rows; ++y)
  {
    const float* fRow = faceId.ptr<float>(y);
    const float* mxRow = distMapX_.ptr<float>(y);
    const float* myRow = distMapY_.ptr<float>(y);
    uchar* gRow = gray.ptr<uchar>(y);
    for (int x = 0; x < faceId.cols; ++x)
    {
      if (fRow[x] < 0.0f) continue;
      const MeshTri& tri = meshTris_[static_cast<size_t>(fRow[x])];
      const Material* mat = tri.mat >= 0 ? &materials_[tri.mat] : nullptr;

      if (!mat || mat->tex.empty() || !tri.hasUV)
      {
        const double kd = mat ? mat->kdGray : 255.0;
        gRow[x] = cv::saturate_cast<uchar>(kd * (0.2 + 0.8 * std::abs((R * tri.n).z())));
        continue;
      }

      double su[3], sv[3], iz[3];
      for (int m = 0; m < 3; ++m)
      {
        const Eigen::Vector3d p = R * tri.v[m] + t;
        iz[m] = 1.0 / p.z();
        su[m] = fx * p.x() * iz[m] + cx;
        sv[m] = fy * p.y() * iz[m] + cy;
      }
      const double xs = mxRow[x], ys = myRow[x];
      const double area = (su[1] - su[0]) * (sv[2] - sv[0]) - (su[2] - su[0]) * (sv[1] - sv[0]);
      if (std::abs(area) < 1e-12) continue;
      double b0 = ((su[1] - xs) * (sv[2] - ys) - (su[2] - xs) * (sv[1] - ys)) / area * iz[0];
      double b1 = ((su[2] - xs) * (sv[0] - ys) - (su[0] - xs) * (sv[2] - ys)) / area * iz[1];
      double b2 = (1.0 - (b0 / iz[0]) - (b1 / iz[1])) * iz[2];
      const double sum = b0 + b1 + b2;
      if (std::abs(sum) < 1e-15) continue;
      b0 /= sum; b1 /= sum; b2 /= sum;               // perspective-correct barycentrics
      const Eigen::Vector2d uv = b0 * tri.uv[0] + b1 * tri.uv[1] + b2 * tri.uv[2];
      gRow[x] = cv::saturate_cast<uchar>(sample(mat->tex, uv.x(), uv.y()));
    }
  }
}

// Edges from geometry only: silhouette, depth jumps (self-occlusion) and creases between faces.
// Immune to texture and lighting. Output is 0/255 like cv::Canny.
void ObjectTracker::geometricEdges(const cv::Mat& depth, const cv::Mat& faceId, cv::Mat& edges8) const
{
  static constexpr double kDepthJumpRel = 0.05;
  const double kCosCrease = std::cos(creaseAngleDeg_ * M_PI / 180.0);

  edges8 = cv::Mat::zeros(depth.size(), CV_8UC1);
  const int H = depth.rows, W = depth.cols;

  auto check = [&](int y, int x, int y2, int x2)
  {
    const double d = depth.at<double>(y, x), d2 = depth.at<double>(y2, x2);
    const bool a = d > 0.0, b = d2 > 0.0;
    if (a != b)
    {
      if (a) edges8.at<uchar>(y, x) = 255; else edges8.at<uchar>(y2, x2) = 255;   // object side
      return;
    }
    if (!a)
      return;
    if (std::abs(d - d2) > kDepthJumpRel * std::min(d, d2))
    {
      if (d < d2) edges8.at<uchar>(y, x) = 255; else edges8.at<uchar>(y2, x2) = 255;   // occluding side
      return;
    }
    const int f = static_cast<int>(faceId.at<float>(y, x));
    const int f2 = static_cast<int>(faceId.at<float>(y2, x2));
    if (f >= 0 && f2 >= 0 && f != f2)
    {
      // abs(): robust to inconsistent triangle winding in the mesh
      if (std::abs(meshTris_[f].n.dot(meshTris_[f2].n)) < kCosCrease)
        edges8.at<uchar>(y, x) = 255;
    }
  };

  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
    {
      if (x + 1 < W) check(y, x, y, x + 1);
      if (y + 1 < H) check(y, x, y + 1, x);
    }
}

// Renders from a pose snapshot into private buffers, then stages the result for the tracking
// loop. Touches only data that is fixed after initRenderer() (mesh, materials, distortion maps,
// cam_omni, renderP_) plus c0Mo, which the constructor sets once -- so it needs no lock of its own
// beyond the hand-off, and never takes data_mutex_.
void ObjectTracker::renderPointCloud(const Eigen::Matrix4d& pose, cv::Mat& depth, cv::Mat& gray) const
{
  depth = cv::Mat(cam_omni.height, cam_omni.width, CV_64F, cv::Scalar(-1));
  gray = cv::Mat::zeros(depth.size(), CV_8U);
  const Eigen::Matrix3f rotation = pose.topLeftCorner<3,3>().cast<float>();
  const Eigen::Vector3f translation = pose.topRightCorner<3,1>().cast<float>();
  for (const auto& point : modelPoints_)
  {
    const Eigen::Vector3f p = rotation * point.getVector3fMap() + translation;
    if (!p.allFinite() || p.z() <= std::max(0.001, double(cam_omni.clip_near))) continue;
    const double x = p.x()/p.z(), y = p.y()/p.z();
    const double factor = 1 + cam_omni.k[0]*(x*x + y*y);
    const int u = cvRound(cam_omni.px*x*factor + cam_omni.u0);
    const int v = cvRound(cam_omni.py*y*factor + cam_omni.v0);
    if (u < 0 || v < 0 || u >= depth.cols || v >= depth.rows) continue;
    double& z = depth.at<double>(v,u);
    if (z < 0 || p.z() < z)
    {
      z = p.z();
      gray.at<uchar>(v,u) = cv::saturate_cast<uchar>(0.299*point.r + 0.587*point.g + 0.114*point.b);
    }
  }
}

void ObjectTracker::renderOnce(const Eigen::Matrix4d& T_world_cur)
{
  auto t_total_start = std::chrono::steady_clock::now();

  // 1. Object pose for the renderer: apply the current relative motion to c0Mo.
  const Eigen::Matrix4d cMo_now = rigidInverse(T_world_cur) * c0Mo;

  // 2. CPU z-buffer: metric depth + face id on the padded pinhole canvas.
  auto t_raster_start = std::chrono::steady_clock::now();
  cv::Mat depth, faceId, gray;
  if (modelPoints_.empty())
  {
    cv::Mat depthPad, facePad;
    rasterizeDepth(cMo_now, depthPad, facePad);
    cv::remap(depthPad, depth, distMapX_, distMapY_, cv::INTER_NEAREST, cv::BORDER_CONSTANT, -1.0);
    cv::remap(facePad, faceId, distMapX_, distMapY_, cv::INTER_NEAREST, cv::BORDER_CONSTANT, -1.0);
    shadeImage(cMo_now, faceId, gray);
  }
  else
    renderPointCloud(cMo_now, depth, gray);
  double raster_ms = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - t_raster_start).count();

  // 5. Edge map.
  cv::Mat newEdges;
  if (edgeMode_ == "canny")
    cv::Canny(gray, newEdges, 150, 300);
  else
    geometricEdges(depth, faceId, newEdges);

  // 6. Reference point cloud from edges + depth.
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud;
  cv::Mat visImg;
  refreshDepth(newEdges, depth, T_world_cur, cloud, visImg);

  // 7. Hand over. The loop publishes and installs it.
  {
    std::lock_guard<std::mutex> lock(renderMutex_);
    renderEdges_ = newEdges;
    renderPointSetImg_ = visImg;
    renderBrightness_ = gray;
    renderCloud_ = cloud;
    renderDonePose_ = T_world_cur;
    renderReady_ = true;
  }

  double total_ms = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - t_total_start).count();
  if (printPerf_)
    std::cout << "[PERF render] total = " << total_ms << " ms (raster " << raster_ms
              << " ms), edge pixels = " << cv::countNonZero(newEdges) << std::endl;
}

void ObjectTracker::renderLoop()
{
  while (true)
  {
    Eigen::Matrix4d T;
    {
      std::unique_lock<std::mutex> lock(renderMutex_);
      renderCv_.wait(lock, [this] { return renderPending_ || renderExit_; });
      if (renderExit_)
        return;
      T = renderReqPose_;
      renderPending_ = false;
    }
    renderOnce(T);
  }
}

void ObjectTracker::requestRerender(const Eigen::Matrix4d& T_world_cur)
{
  {
    std::lock_guard<std::mutex> lock(renderMutex_);
    // If one is already queued, just update the pose: rendering the newest is strictly better.
    renderReqPose_ = T_world_cur;
    renderPending_ = true;
  }
  renderCv_.notify_one();
}

// Called with data_mutex_ held. Returns true if a render was installed.
bool ObjectTracker::commitRender()
{
  cv::Mat newEdges, visImg, brightness;
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud;
  Eigen::Matrix4d T;
  {
    std::lock_guard<std::mutex> lock(renderMutex_);
    if (!renderReady_)
      return false;
    newEdges = renderEdges_;
    visImg = renderPointSetImg_;
    brightness = renderBrightness_;
    cloud = renderCloud_;
    T = renderDonePose_;
    renderEdges_.release();
    renderPointSetImg_.release();
    renderBrightness_.release();
    renderCloud_.reset();
    renderReady_ = false;
  }

  edges = newEdges;
  lastBrightnessImg_ = brightness;
  lastPointSetImg_ = visImg;

  // The cloud was built in the frame the render was requested from, so the reference pose must be
  // installed together with it.
  ref_.tr_ = Transformation(T);

  std_msgs::Header header;
  header.stamp = fake_time_;
  fake_time_ += ros::Duration(0.1);

  refPCMap_.emplace(header.stamp, cloud);
  while (refPCMap_.size() > REF_HISTORY_LENGTH_)
    refPCMap_.erase(refPCMap_.begin());

  brightness_pub_.publish(cv_bridge::CvImage(header, "mono8", brightness).toImageMsg());
  pointSet_pub_.publish(cv_bridge::CvImage(header, "bgr8", visImg).toImageMsg());
  return true;
}

}  // namespace edft_core
