#!/usr/bin/env python3
"""Run the Cheez-It tracking example from a sourced ROS workspace."""
import argparse
import tempfile
from pathlib import Path
import os
import pty
import signal
import subprocess
import sys
import time

import rosgraph
import rospy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image

# Oldest event of the 20k window at the operator-selected playback packet.
target = rospy.Time(1779168700, 694990336)
parser = argparse.ArgumentParser(description="Play the EDFT Cheez-It example")
parser.add_argument("bag", type=Path)
parser.add_argument("--model", type=Path, help="Textured OBJ or colored XYZ PLY")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
if not args.bag.is_file(): parser.error("bag file does not exist")
output = args.output or Path(tempfile.mkdtemp(prefix="edft-demo-"))
output.mkdir(parents=True, exist_ok=True)
command = ["roslaunch", "edft_core", "edft.launch", "output_dir:=" + str(output.resolve())]
if args.model:
    if not args.model.is_file(): parser.error("model file does not exist")
    command.append("model:=" + str(args.model.resolve()))
print("Trajectory directory:", output, flush=True)
master, slave = pty.openpty()
launch = subprocess.Popen(command, stdin=slave)
os.close(slave)
started = False
previous = None

def on_edf(msg):
    global started, previous
    stamp = msg.header.stamp
    if not started and previous is not None and previous < target <= stamp:
        os.write(master, b"g")
        started = True
        print("Triggered at event time %.6f" % stamp.to_sec(), flush=True)
    previous = stamp

try:
    while launch.poll() is None and not rosgraph.is_master_online():
        time.sleep(0.1)
    if launch.poll() is None:
        rospy.init_node("edft_demo", disable_signals=True)
        rospy.Subscriber("/edft/response", Image, on_edf, queue_size=1, buff_size=4194304)
        print("Waiting for Cheez-It initialization at %.6f" % target.to_sec(), flush=True)
        times = []
        stamps = []
        def record_pose(msg):
            times.append(time.monotonic())
            stamps.append(msg.header.stamp.to_sec())
        poses = rospy.Subscriber("/edft_tracking/pose_pub", PoseStamped,
                                 record_pose, queue_size=100)
        deadline = time.monotonic() + 20
        while not poses.get_num_connections():
            if time.monotonic() > deadline or launch.poll() is not None:
                raise RuntimeError("Tracking node did not become ready")
            time.sleep(0.1)
        subprocess.run(["rosbag", "play", "--delay=2", str(args.bag.resolve())],
                       stdout=subprocess.DEVNULL, check=True, timeout=30)
        time.sleep(0.4)
        if len(times) < 2:
            raise RuntimeError("No measurable pose stream")
        # Timestamp denotes the oldest event in the final 20k window.
        if stamps[-1] < 1779168705.481525 - 0.001:
            raise RuntimeError("Tracking stopped before the final event window at %.6f" % stamps[-1])
        rate = (len(times) - 1) / (times[-1] - times[0])
        print("Pose samples: %d, mean %.1f Hz" % (len(times), rate), flush=True)
    else:
        raise RuntimeError("roslaunch exited during startup")
except KeyboardInterrupt:
    pass
finally:
    if launch.poll() is None:
        launch.send_signal(signal.SIGINT)
        launch.wait()
    os.close(master)
