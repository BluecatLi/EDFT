cmake_minimum_required(VERSION 2.8.3)
project(edft_representation)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-O3")

find_package(catkin_simple REQUIRED)
catkin_simple(ALL_DEPS_REQUIRED)

find_package(OpenCV REQUIRED)

include_directories(include ${catkin_INCLUDE_DIRS})

cs_add_executable(edft_representation
    src/EdfGenerator.cpp
    src/EdfGeneratorNode.cpp
)

target_link_libraries(edft_representation
   ${catkin_LIBRARIES}
   ${OpenCV_LIBRARIES}
)

cs_install()
