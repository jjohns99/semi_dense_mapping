cmake_minimum_required(VERSION 2.8.3)
project(semi_dense_mapping)

set(CMAKE_CXX_STANDARD 14)
#if (NOT CMAKE_BUILD_TYPE)
#    # Options: Debug, Release, MinSizeRel, RelWithDebInfo
#    message(STATUS "No build type selected, default to Release")
set(CMAKE_BUILD_TYPE "Release")
#endif()

set(CMAKE_CXX_FLAGS "-fopenmp")

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  sensor_msgs
  geometry_msgs
  nav_msgs
  cv_bridge
  image_transport
  message_generation
)
find_package(Eigen3 REQUIRED)
find_package(OpenCV 4.4.0 REQUIRED)
find_package(Ceres REQUIRED)

################################################
## Declare ROS dynamic reconfigure parameters ##
################################################

## To declare and build dynamic reconfigure parameters within this
## package, follow these steps:
## * In the file package.xml:
##   * add a build_depend and a run_depend tag for "dynamic_reconfigure"
## * In this file (CMakeLists.txt):
##   * add "dynamic_reconfigure" to
##     find_package(catkin REQUIRED COMPONENTS ...)
##   * uncomment the "generate_dynamic_reconfigure_options" section below
##     and list every .cfg file to be processed

# Generate dynamic reconfigure parameters in the 'cfg' folder
#generate_dynamic_reconfigure_options(
#
#)

add_message_files(
  DIRECTORY msg
  FILES
  FeatData.msg
  TrackedFeats.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
)

catkin_package(
  INCLUDE_DIRS include
#  LIBRARIES
  CATKIN_DEPENDS roscpp rospy sensor_msgs geometry_msgs nav_msgs cv_bridge image_transport message_runtime
#  DEPENDS system_lib
)

include_directories(include ${catkin_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIRS} ${CERES_INCLUDE_DIRS})

## Declare a C++ executable
add_executable(feature_tracker
            src/feature_tracker.cpp)
add_dependencies(feature_tracker ${catkin_EXPORTED_TARGETS})
target_link_libraries(feature_tracker ${catkin_LIBRARIES} ${OpenCV_LIBS})

add_executable(depth_estimator
            src/depth_estimator.cpp
            src/reprojection_residual.cpp)
add_dependencies(depth_estimator ${catkin_EXPORTED_TARGETS})
target_link_libraries(depth_estimator ${catkin_LIBRARIES} ${CERES_LIBRARIES})
