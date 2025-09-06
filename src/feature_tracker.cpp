#include "feature_tracker.h"

namespace tracker
{

FeatureTracker::FeatureTracker():
  nh_(),
  nh_private_("~"),
  it_(nh_)
{
  string img_topic, pose_topic;
  nh_private_.param<int>("/img_w", img_w_, 640);
  nh_private_.param<int>("/img_h", img_h_, 480);
  if(!nh_private_.getParam("/img_topic", img_topic) || !nh_private_.getParam("/pose_topic", pose_topic))
    ROS_FATAL("Need image and pose topic names!!");

  //these callback queues are huge. Better way to deal with pose/img mismatch in queues?
  // -sometimes processing takes too long and the queue fills with images and some images
  //  are dropped, so the associated pose message can't be matched to an image. Need a 
  //  way to detect this and discard the pose without discarding all images in the queue
  image_sub_ = nh_.subscribe(img_topic, 1000, &FeatureTracker::imageCallback, this);
  pose_sub_ = nh_.subscribe(pose_topic, 1000, &FeatureTracker::poseCallback, this);

  feat_pub_ = nh_.advertise<semi_dense_mapping::TrackedFeats>("tracked_features", 10);

  nh_private_.param<bool>("/pub_draw_feats", pub_draw_feats_, true);
  if(pub_draw_feats_)
    draw_img_pub_ = it_.advertise("features_image", 1);

  getCameraMat();
  setupGF2T();
  setupKLT();
  setupImagePartitions();

  double parallax_threshold;
  nh_private_.param<double>("/parallax_threshold", parallax_threshold, 10.0);
  feat_manager_ = FeatureManager(K_, parallax_threshold);
  
  tf_init_ = false;
}

void FeatureTracker::getCameraMat()
{
  double k1, k2, p1, p2, fx, fy, cx, cy; 
  nh_private_.param<double>("/distortion_parameters/k1", k1, 0.0);
  nh_private_.param<double>("/distortion_parameters/k2", k2, 0.0);
  nh_private_.param<double>("/distortion_parameters/p1", p1, 0.0);
  nh_private_.param<double>("/distortion_parameters/p2", p2, 0.0);
  nh_private_.param<double>("/distortion_parameters/fx", fx, 600.0);
  nh_private_.param<double>("/distortion_parameters/fy", fy, 600.0);
  nh_private_.param<double>("/distortion_parameters/cx", cx, 320.0);
  nh_private_.param<double>("/distortion_parameters/cy", cy, 240.0);
  K_ = (cv::Mat_<double>(3,3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
  K_inv_ = K_.inv();

  R_bc_ = Matrix3d::Identity();//<< 1, 0, 0, 0, 0, -1, 0, 1, 0; //TODO: read in from ros
}

void FeatureTracker::setupGF2T()
{
  int subpix_win_size;
  nh_private_.param<int>("/gf2t/max_corners", gf2t_max_corners_, 100);
  nh_private_.param<double>("/gf2t/quality_level", gf2t_quality_level_, 0.05);
  nh_private_.param<int>("/gf2t/min_distance", gf2t_min_distance_, 5);
  nh_private_.param<int>("/gf2t/subpix_win_size", subpix_win_size, 10);
  nh_private_.param<int>("/gf2t/subpix_max_iter", subpix_max_iter_, 10);
  nh_private_.param<double>("/gf2t/subpix_eps", subpix_eps_, 0.03);

  subpix_win_size_ = cv::Size(subpix_win_size, subpix_win_size);
  subpix_criteria_ = cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, subpix_max_iter_, subpix_eps_);
}

void FeatureTracker::setupKLT()
{
  int klt_win_size;
  nh_private_.param<int>("/klt/win_size", klt_win_size, 31);
  nh_private_.param<int>("/klt/max_level", klt_max_level_, 3);
  nh_private_.param<int>("/klt/max_iter", klt_max_iter_, 30);
  nh_private_.param<double>("/klt/eps", klt_eps_, 0.03);
  nh_private_.param<bool>("/klt/filter_from_vio", filter_from_vio_, false);
  nh_private_.param<double>("/klt/min_dist_from_epi", min_dist_from_epi_, 3.0);

  klt_win_size_ = cv::Size(klt_win_size, klt_win_size);
  klt_criteria_ = cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, klt_max_iter_, klt_eps_);
}

void FeatureTracker::setupImagePartitions()
{
  int part_w, part_h;
  nh_private_.param<int>("/part_w", part_w, 1);
  nh_private_.param<int>("/part_h", part_h, 1);
  num_part_w_ = part_w;
  num_part_h_ = part_h;

  int box_w = img_w_/part_w;
  int box_h = img_h_/part_h;

  int x, y, w, h;

  for(int i = 0; i < part_h; i++)
  {
    for(int j = 0; j < part_w; j++)
    {
      x = j * box_w;
      if(j == (part_w - 1))
        w = img_w_ - x;
      else
        w = box_w;
      y = i * box_h;
      if(i == (part_h - 1))
        h = img_h_ - y;
      else
        h = box_h;
      cv::Rect new_part(x,y,w,h);
      part_rects_.push_back(new_part);
    }
  }
}

void FeatureTracker::process()
{
  nav_msgs::OdometryConstPtr pose_msg = pose_msg_queue_.front();
  pose_msg_queue_.pop();
  sensor_msgs::ImageConstPtr img_msg = img_msg_queue_.front();
  img_msg_queue_.pop();

  while(!(img_msg->header.stamp.sec == pose_msg->header.stamp.sec && img_msg->header.stamp.nsec == pose_msg->header.stamp.nsec))
  {
    if(img_msg_queue_.empty())
    {
      //TODO: things break if this happens. Need to come up with better msg management.
      ROS_ERROR("Can't find image that matches pose! Resetting features and clearing msg queues...");
      feat_manager_.clear_all();

      //this is how you clear a queue
      queue<nav_msgs::OdometryConstPtr> temp;
      swap(pose_msg_queue_, temp);
      return;
    }
    img_msg = img_msg_queue_.front();
    img_msg_queue_.pop();
  }
  
  cv_bridge::CvImageConstPtr cv_ptr;
  try
  {
    cv_ptr = cv_bridge::toCvCopy(img_msg, sensor_msgs::image_encodings::BGR8);
  }
  catch(cv_bridge::Exception& e)
  {
    ROS_ERROR("cv_bridge exception: %s", e.what());
    return;
  }

  cv::cvtColor(cv_ptr->image, current_img_, cv::COLOR_BGR2GRAY);
  current_img_id_ = img_msg->header.seq;

  extractRelativePose(pose_msg);

  processCurrentImage();
  pubTrackedFeatures(pose_msg, current_img_id_);

  if(pub_draw_feats_)
  {
    cv_bridge::CvImage img_bridge;
    sensor_msgs::Image draw_img_msg;
    cv::Mat draw_img = feat_manager_.get_draw_img(current_img_, current_img_id_);
    img_bridge = cv_bridge::CvImage(img_msg->header, sensor_msgs::image_encodings::RGB8, draw_img);
    img_bridge.toImageMsg(draw_img_msg);
    draw_img_pub_.publish(draw_img_msg);
    // cv::imshow("feats", draw_img);
    // cv::waitKey(1);
  }

}

void FeatureTracker::imageCallback(const sensor_msgs::ImageConstPtr msg)
{
  // auto start = chrono::high_resolution_clock::now();
  // cout << "t: " << chrono::duration_cast<chrono::milliseconds>(chrono::high_resolution_clock::now() - start).count() << endl;
  img_msg_queue_.push(msg);
}

void FeatureTracker::poseCallback(const nav_msgs::OdometryConstPtr msg)
{
  pose_msg_queue_.push(msg);
  if(!img_msg_queue_.empty())
  {
    auto start = chrono::high_resolution_clock::now();
    process();
    // cout << "t: " << chrono::duration_cast<chrono::milliseconds>(chrono::high_resolution_clock::now() - start).count() << endl;
  }
}

void FeatureTracker::extractRelativePose(const nav_msgs::OdometryConstPtr pose_msg)
{
  current_t_ << pose_msg->pose.pose.position.x, pose_msg->pose.pose.position.y, pose_msg->pose.pose.position.z;
  Quaterniond q(pose_msg->pose.pose.orientation.w, -pose_msg->pose.pose.orientation.x, -pose_msg->pose.pose.orientation.y, -pose_msg->pose.pose.orientation.z);
  current_R_ = q.toRotationMatrix();
  if(pose_msg->header.frame_id == "world")
  {
    Matrix3d R_ic = R_bc_ * current_R_;
    current_R_ = R_ic;
  }

  if(!tf_init_)
  {
    prev_R_ = current_R_;
    prev_t_ = current_t_;
    tf_init_ = true;
    return;
  }
  
  rel_R_ = current_R_ * prev_R_.transpose();
  rel_t_ = prev_R_ * (current_t_ - prev_t_);

  prev_R_ = current_R_;
  prev_t_ = current_t_;
}

void FeatureTracker::processCurrentImage()
{
  if(feat_manager_.feats.size())
    findOpticFlow();

  vector<cv::Point2f> feat_new;
  findNewFeatures(feat_new);

  cv::Mat R;
  cv::eigen2cv(current_R_, R);
  feat_manager_.new_features(feat_new, current_img_id_, R);

  prev_img_ = current_img_.clone();
  feat_manager_.clear_inactive();
}

void FeatureTracker::findNewFeatures(vector<cv::Point2f>& feat_new)
{
  cv::Mat img_crop, mask_crop;
  cv::Mat mask = cv::Mat::ones(current_img_.size(), CV_8UC1)*255;
  createMask(mask);
  vector<int> active_pts_per_part;
  findActivePtsPerPart(active_pts_per_part);

  vector<cv::Point2f> feat_part;
  int max_corners;
  for(int i = 0; i < part_rects_.size(); i++)
  {
    img_crop = current_img_(part_rects_[i]);
    mask_crop = mask(part_rects_[i]);
    max_corners = gf2t_max_corners_ - active_pts_per_part[i];
    if(max_corners <= 0)
      continue;

    cv::goodFeaturesToTrack(img_crop, feat_part, max_corners, gf2t_quality_level_, gf2t_min_distance_, mask_crop);

    if(!feat_part.size())
      continue;

    cv::cornerSubPix(img_crop, feat_part, subpix_win_size_, cv::Size(-1,-1), subpix_criteria_);

    for(int j = 0; j < feat_part.size(); j++)
    {
      feat_part[j] = feat_part[j] + cv::Point2f(part_rects_[i].x, part_rects_[i].y);
    }

    feat_new.insert(feat_new.end(), feat_part.begin(), feat_part.end());
    feat_part.clear();
  }
}

void FeatureTracker::findOpticFlow()
{
  vector<cv::Point2f> feat_active;
  vector<int> feat_ids;
  feat_manager_.get_active_feats(feat_active, feat_ids);

  if(!feat_active.size())
    return;

  vector<cv::Point2f> feat_next;
  vector<uchar> status;
  vector<float> err;
  cv::calcOpticalFlowPyrLK(prev_img_, current_img_, feat_active, feat_next, status, err, klt_win_size_, klt_max_level_, klt_criteria_);
  filterMatches(feat_active, feat_next, status);

  for(int i = 0; i < status.size(); i++)
  {
    if(status[i] == 1)
    {
      cv::Mat R;
      cv::eigen2cv(current_R_, R);
      feat_manager_.update_single(feat_ids[i], feat_next[i], current_img_id_, R);
    }
  }

  feat_manager_.label_inactive(feat_ids, status);
  active_pts_.clear();
  filterPoints(feat_next, status, active_pts_);
}

void FeatureTracker::filterMatches(vector<cv::Point2f> feat_prev, vector<cv::Point2f> feat_next, vector<uchar>& status)
{
  if(filter_from_vio_)
  {
    //this method isn't rejecting any points. Correct way to calculate distance to epiline in pixels?    
    Matrix3d K_inv_eig;
    cv::cv2eigen(K_inv_, K_inv_eig);
    Matrix3d F = K_inv_eig.transpose() * skew(rel_t_) * rel_R_ * K_inv_eig;
    cv::Mat F_cv;
    cv::eigen2cv(F, F_cv);

    cv::Mat pt1(3,1,CV_64F);
    cv::Mat pt2(3,1,CV_64F);
    for(int i = 0; i < status.size(); i++)
    {
      if(status[i])
      {
        pt1.at<double>(0,0) = feat_prev[i].x;
        pt1.at<double>(1,0) = feat_prev[i].y;
        pt1.at<double>(2,0) = 1;

        pt2.at<double>(0,0) = feat_next[i].x;
        pt2.at<double>(1,0) = feat_next[i].y;
        pt2.at<double>(2,0) = 1;

        cv::Mat d = pt2.t() * F_cv * pt1;
        // cout << d.at<double>(0,0) << endl;
        if(d.at<double>(0,0) > min_dist_from_epi_)
          status[i] = 0;
      }
    }
  }
  else
  { 
    vector<cv::Point2f> good_feats_prev, good_feats_next;
    filterPoints(feat_prev, status, good_feats_prev);
    filterPoints(feat_next, status, good_feats_next);

    if(good_feats_prev.size() < 8)
      return; 

    vector<uchar> good;
    cv::findFundamentalMat(feat_prev, feat_next, cv::FM_RANSAC, 1, 0.99, good);

    int good_it = 0;
    for(int i = 0; i < status.size(); i++)
    {
      if(status[i] != 1)
        continue;
      
      if(!good[good_it++])
        status[i] = 0;
    }
  }
  
}

void FeatureTracker::filterPoints(vector<cv::Point2f> pts, vector<uchar> status, vector<cv::Point2f>& filtered_pts)
{
  for(int i = 0; i < status.size(); i++)
  {
    if(status[i] == 1)
      filtered_pts.push_back(pts[i]);
  }
}

void FeatureTracker::createMask(cv::Mat& mask)
{
  for(auto pt : active_pts_)
  {
    cv::circle(mask, pt, gf2t_min_distance_, cv::Scalar(0), -1);
  }
}

void FeatureTracker::findActivePtsPerPart(vector<int>& active_pts_per_part)
{
  for(int i = 0; i < part_rects_.size(); i++)
  {
    active_pts_per_part.push_back(0);
  }

  int x_bin, y_bin;
  int w = part_rects_[0].width;
  int h = part_rects_[0].height;
  for(auto pt : active_pts_)
  {
    x_bin = pt.x / w;
    y_bin = pt.y / h;
    active_pts_per_part[y_bin*num_part_w_ + x_bin]++;
  }
}

void FeatureTracker::pubTrackedFeatures(const nav_msgs::OdometryConstPtr new_pose, const int image_id)
{
  semi_dense_mapping::TrackedFeats feats_msg;
  Feature feat;
  semi_dense_mapping::FeatData feat_data;
  geometry_msgs::Point pt, norm_pt;

  for(auto map_feat : feat_manager_.feats)
  {
    feat = map_feat.second;
    if(!feat.active || !feat.high_parallax)
      continue;
    
    feat_data.pts.clear();
    feat_data.norm_pts.clear();
    feat_data.img_ids.clear();

    feat_data.feat_id = feat.feat_id;
    for(int i = 0; i < feat.pts.size(); i++)
    {
      pt.x = feat.pts[i].x;
      pt.y = feat.pts[i].y;
      pt.z = 1.0;

      norm_pt.x = feat.norm_pts[i].x;
      norm_pt.y = feat.norm_pts[i].y;
      norm_pt.z = 1.0;

      feat_data.pts.push_back(pt);
      feat_data.norm_pts.push_back(norm_pt);
      feat_data.img_ids.push_back(feat.image_ids[i]);
    }

    feats_msg.feats.push_back(feat_data);
  }
  
  feats_msg.header = new_pose->header;
  feats_msg.new_pose = new_pose->pose.pose;
  feats_msg.image_id = image_id;

  feat_pub_.publish(feats_msg);
}

Matrix3d FeatureTracker::skew(const Vector3d v)
{
  Matrix3d v_x;
  v_x << 0, -v(2), v(1),
        v(2), 0, -v(0),
        -v(1), v(0), 0;
  return v_x;
}

} //namespace tracker



int main(int argc, char **argv)
{
  ros::init(argc, argv, "feature_tracker");
  tracker::FeatureTracker *feat = new tracker::FeatureTracker();

  ros::spin();

  return 0;
}
