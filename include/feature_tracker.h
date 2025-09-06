#ifndef FEATURE_TRACKER_H
#define FEATURE_TRACKER_H

#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Point.h>
#include <nav_msgs/Odometry.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/image_encodings.h>
#include "semi_dense_mapping/FeatData.h"
#include "semi_dense_mapping/TrackedFeats.h"
#include <Eigen/Dense>
#include <opencv2/core/eigen.hpp>
#include <opencv2/opencv.hpp>
#include <vector>
#include <queue>
#include <string>
#include <cmath>
#include <chrono>
#include "feature.h"

using namespace std;
using namespace Eigen;

namespace tracker
{

class FeatureTracker
{
public:
  FeatureTracker();
  float spin();

private:
  ros::NodeHandle nh_;
  ros::NodeHandle nh_private_;
  image_transport::ImageTransport it_;
  ros::Subscriber image_sub_;
  ros::Subscriber pose_sub_;
  image_transport::Publisher draw_img_pub_;
  ros::Publisher feat_pub_;

  queue<sensor_msgs::ImageConstPtr> img_msg_queue_;
  queue<nav_msgs::OdometryConstPtr> pose_msg_queue_;

  cv::Mat current_img_, prev_img_;
  int current_img_id_;
  int img_w_;
  int img_h_;
  int num_part_w_;
  int num_part_h_;

  Matrix3d current_R_, prev_R_, rel_R_;
  Vector3d current_t_, prev_t_, rel_t_;
  Matrix3d R_bc_; //rotation from body to camera
  bool tf_init_;
  double min_dist_from_epi_;

  cv::Mat K_;
  cv::Mat K_inv_;
  vector<cv::Rect> part_rects_;

  FeatureManager feat_manager_;
  bool pub_draw_feats_;
  bool filter_from_vio_;

  int gf2t_max_corners_;
  double gf2t_quality_level_;
  int gf2t_min_distance_;
  cv::Size subpix_win_size_;
  int subpix_max_iter_;
  double subpix_eps_;
  cv::TermCriteria subpix_criteria_;

  cv::Size klt_win_size_;
  int klt_max_level_;
  int klt_max_iter_;
  double klt_eps_;
  cv::TermCriteria klt_criteria_;

  vector<cv::Point2f> active_pts_;

  void getCameraMat();
  void setupGF2T();
  void setupKLT();
  void setupImagePartitions();
  void imageCallback(const sensor_msgs::ImageConstPtr msg);
  void poseCallback(const nav_msgs::OdometryConstPtr msg);
  void extractRelativePose(const nav_msgs::OdometryConstPtr pose_msg);
  void process();
  void processCurrentImage();
  void findNewFeatures(vector<cv::Point2f>& feat_new);
  void findOpticFlow();
  void filterMatches(vector<cv::Point2f> feat_prev, vector<cv::Point2f> feat_next, vector<uchar>& status);
  void filterPoints(vector<cv::Point2f> pts, vector<uchar> status, vector<cv::Point2f>& filtered_pts);
  void createMask(cv::Mat& mask);
  void findActivePtsPerPart(vector<int>& active_pts_per_part);
  void pubTrackedFeatures(const nav_msgs::OdometryConstPtr new_pose, const int image_id);
  Matrix3d skew(const Vector3d v);

};
} //namespace tracker

#endif
