#!/usr/bin/env python3
"""Publish the original experimental interfaces from camera-frame object poses."""
import rospy
from geometry_msgs.msg import Pose, Twist
from std_msgs.msg import Float64MultiArray

def relay(pose):
    p, q = pose.position, pose.orientation
    array.publish(Float64MultiArray(data=[p.x, p.y, p.z, q.x, q.y, q.z, q.w]))
    msg = Twist()
    msg.linear.x, msg.linear.y, msg.linear.z = p.x, p.y, p.z
    msg.angular.x, msg.angular.y, msg.angular.z = q.x, q.y, q.z
    twist.publish(msg)

if __name__ == '__main__':
    rospy.init_node('edft_servo_adapter')
    array = rospy.Publisher('franka/sharedmessage', Float64MultiArray, queue_size=1)
    twist = rospy.Publisher('/twist_msg', Twist, queue_size=1)
    rospy.Subscriber('/edft/object_pose', Pose, relay, queue_size=1)
    rospy.spin()
