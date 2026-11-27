#include <edft_core/container/ResidualItem.h>

edft_core::container::ResidualItem::ResidualItem() = default;

edft_core::container::ResidualItem::ResidualItem(
  const double x,
  const double y,
  const double z)
{
  initialize(x,y,z);
}

void edft_core::container::ResidualItem::initialize(
  const double x,
  const double y,
  const double z)
{
  p_ = Eigen::Vector3d(x,y,z);
}