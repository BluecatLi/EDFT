#ifndef EDFT_CORE_PARAMS_HELPER_H
#define EDFT_CORE_PARAMS_HELPER_H

#pragma once
#include <string>
#include <ros/ros.h>

namespace edft_core
{
namespace tools
{

template<typename T>
T param(const ros::NodeHandle &nh, const std::string &name, const T &defaultValue)
{
  if (nh.hasParam(name))
  {
    T v;
    nh.param<T>(name, v, defaultValue);
    ROS_INFO_STREAM("Found parameter: " << name << ", value: " << v);
    return v;
  }
  ROS_WARN_STREAM("Cannot find value for parameter: " << name << ", assigning default: " << defaultValue);
  return defaultValue;
}
} // tools
} // edft_core

#endif //EDFT_CORE_PARAMS_HELPER_H
