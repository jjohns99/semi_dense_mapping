#ifndef DEPTH_ESTIMATOR_H
#define DEPTH_ESTIMATOR_H

#include <ros/ros.h>
#include <sensor_msgs/PointCloud.h>
#include <geometry_msgs/Pose.h>
#include <geometry_msgs/Point.h>
#include <std_msgs/Header.h>
#include "semi_dense_mapping/FeatData.h"
#include "semi_dense_mapping/TrackedFeats.h"
#include <Eigen/Dense>
#include <ceres/ceres.h>
#include <map>
#include <utility>
#include <cmath>
#include "reprojection_residual.h"

using namespace std;
using namespace Eigen;

namespace depth_estimator
{

class DepthEstimator
{
public:
  DepthEstimator();
  float spin();

private:
  ros::NodeHandle nh_;
  ros::NodeHandle nh_private_;
  ros::Subscriber feat_sub_;
  ros::Publisher cam_cloud_pub_;
  ros::Publisher world_cloud_pub_;

  Matrix3d K_;
  Matrix3d K_inv_;
  Matrix3d R_bc_;
  Matrix2d sqrt_W_;

  double max_dist_;

  int current_frame_id_;
  int oldest_covisible_frame_;
  vector<pair<vector<int>, vector<Vector2d>>> measurements_;
  vector<double*> Lambda_;

  map<int, Matrix4d> poses_;
  map<int, Matrix4d> relative_poses_;

  vector<Vector2d> visible_pts_;

  ceres::Solver::Options solver_options_;

  void getCameraMat();
  void getSolverOptions();
  void featCallback(semi_dense_mapping::TrackedFeats msg);
  Matrix4d getTxMat(geometry_msgs::Pose pose, std_msgs::Header header); 
  void getMeasurements(vector<semi_dense_mapping::FeatData> feats);
  void calculateRelativePoses();
  void buildProblem(ceres::Problem& problem);
  void solveProblem(ceres::Problem& problem);
  void pubPointCloud(const std_msgs::Header header);
  Matrix4d txInverse(const Matrix4d T);
};

} //namespace depth_estimator

#endif