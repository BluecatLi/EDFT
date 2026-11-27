cmake_minimum_required(VERSION 2.8.3)
project(edft_core)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-O3")

find_package(catkin_simple REQUIRED)
catkin_simple(ALL_DEPS_REQUIRED)

find_package(OpenCV REQUIRED)

include_directories(
    ${OpenCV_INCLUDE_DIRS})

set(HEADERS
  include/edft_core/core/RegProblemLM.h
  include/edft_core/core/RegProblemSolverLM.h
  include/edft_core/optimization/OptimizationFunctor.h
  include/edft_core/container/CameraSystem.h
  include/edft_core/container/ResidualItem.h
  include/edft_core/container/EdfObservation.h
  include/edft_core/tools/Visualization.h
  include/edft_core/tools/utils.h
  include/edft_core/tools/TicToc.h
  include/edft_core/tools/cayley.h
  include/edft_core/tools/params_helper.h
  include/edft_core/core/camera_omni.h)

set(SOURCES
  src/core/RegProblemLM.cpp
  src/core/RegProblemSolverLM.cpp
  src/container/CameraSystem.cpp
  src/container/ResidualItem.cpp
  src/tools/Visualization.cpp
  src/tools/cayley.cpp
  src/core/camera_omni.cpp)

cs_add_library(${PROJECT_NAME}_LIB ${SOURCES} ${HEADERS})

cs_add_executable(edft_tracker src/ObjectTrackerNode.cpp
    src/ObjectTracker.cpp include/edft_core/ObjectTracker.h)
target_link_libraries(edft_tracker
    ${PROJECT_NAME}_LIB
    ${catkin_LIBRARIES}
    ${OpenCV_LIBRARIES}
    yaml-cpp
)
