#ifndef EDFT_CORE_TOOLS_CAYLEY_H
#define EDFT_CORE_TOOLS_CAYLEY_H

#include <Eigen/Eigen>
namespace edft_core
{
namespace tools
{
Eigen::Matrix3d cayley2rot( const Eigen::Vector3d & cayley);
}// namespace tools
}// namespace edft_core

#endif //EDFT_CORE_TOOLS_CAYLEY_H
