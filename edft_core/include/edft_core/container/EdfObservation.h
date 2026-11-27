#pragma once
#include <map>
#include <cv_bridge/cv_bridge.h>
namespace edft_core { namespace container {
struct EdfObservation { cv_bridge::CvImagePtr response; };
using EdfHistory = std::map<ros::Time, EdfObservation>;
} }
