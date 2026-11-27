# EDFT

EDFT estimates the 6-DoF pose variation of a known object from monocular events and an initial pose. The Cheez-It example uses the latest 20,000 events and a density-dependent radial kernel. The lower-right rqt panel overlays red model points on the event distance field.

## Build

Use ROS Noetic on Ubuntu 20.04, a C++14 compiler, OpenCV, PCL, yaml-cpp, catkin tools, rosdep and vcstool. Put this repository at `~/edft_ws/src/EDFT`. The manifest pins the source dependencies used by the example.

```bash
source /opt/ros/noetic/setup.bash
cd ~/edft_ws
vcs import src < src/EDFT/dependencies.repos
rosdep install --from-paths src/EDFT src/rpg_dvs_ros/dvs_msgs src/catkin_simple src/eigen_catkin src/eigen_checks src/gflags_catkin src/glog_catkin src/minkindr src/minkindr_ros/minkindr_conversions --ignore-src -y
catkin build edft_representation edft_core
source devel/setup.bash
```

## Cheez-It example

Run the bundled example from the workspace root on a graphical desktop. The recording in `examples/cheezit.bag` (22.2 MiB) contains compressed raw events, including the lead-in for initialization. The script launches the viewer, starts tracking at the recorded initial pose, plays the bag once, checks pose coverage and saves a trajectory. The bundled OBJ, material file and six texture images are the default model.

```bash
python3 src/EDFT/examples/demo.py src/EDFT/examples/cheezit.bag --output /tmp/edft-demo
```

The upper-right panel shows the white-background EDF on `/edft/edf`. The lower-right panel uses `/edft/reprojection`. Pose variation relative to initialization is published on `/edft_tracking/pose_pub`. The solver also publishes camera-frame object poses on `/edft/object_pose` in analytical mode.

## Models and other recordings

The renderer accepts a textured OBJ or a dense, colored XYZ PLY in metres. The PLY renderer downsamples at 0.4 mm, projects RGB points with depth testing and uses Canny edges. Supply camera intrinsics and the initial pose for the model's own coordinate frame. The sample calibration and initial pose are specific to this recording. The full 5events16 dataset and the PLY models used in the paper are available on the [project website](https://bluecatli.github.io/EDFT_page/).

```bash
python3 src/EDFT/examples/demo.py src/EDFT/examples/cheezit.bag --model /absolute/path/to/cheezit.ply
```

For interactive playback run `roslaunch edft_core edft.launch`, start your event stream, and press **g** in the launch terminal at the initial pose. Configure `model:=...` and `output_dir:=...` as needed. The default trajectory is `~/.ros/edft/result.txt`; each run in the same output directory replaces that file. The EDF generator accepts timestamps from any recording epoch by default. The optional servo message bridge is opt-in with `servo_adapter:=true`.

## Citation and attribution

Yufan Kang, Ryoichi Ishikawa, Guillaume Caron and Takeshi Oishi. “Event-based 6-DoF object tracking with distance field reaching 130 Hz.” IEEE Robotics and Automation Letters, 2026. [Paper and BibTeX](https://bluecatli.github.io/EDFT_page/).

EDFT builds on the ESVO codebase of Yi Zhou and collaborators. The source code is licensed under [GPLv3](LICENSE).
