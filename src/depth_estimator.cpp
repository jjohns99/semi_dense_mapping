#include "depth_estimator.h"

namespace depth_estimator
{

DepthEstimator::DepthEstimator() :
  nh_(),
  nh_private_("~")
{
  feat_sub_ = nh_.subscribe("tracked_features", 1, &DepthEstimator::featCallback, this);
  cam_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud>("depth_estimator/camcloud", 10);
  world_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud>("depth_estimator/worldcloud", 10);

  getCameraMat();
  getSolverOptions();

  double x_stdev_pix, y_stdev_pix;
  nh_private_.param<double>("/depth_estimator/x_stdev", x_stdev_pix, 1.0);
  nh_private_.param<double>("/depth_estimator/y_stdev", y_stdev_pix, 1.0);
  nh_private_.param<double>("/depth_estimator/max_dist", max_dist_, 10);
  Matrix2d Q_inv = (K_inv_.transpose() * DiagonalMatrix<double, 3>(x_stdev_pix, y_stdev_pix, 0) * K_inv_).block<2,2>(0,0).inverse();
  sqrt_W_ = Matrix2d::Identity(); //DiagonalMatrix<double, 2>(sqrt(Q_inv(0,0)), sqrt(Q_inv(1,1)));
}


void DepthEstimator::getCameraMat()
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
  K_ << fx, 0, cx, 0, fy, cy, 0, 0, 1;
  K_inv_ = K_.inverse();

  R_bc_ = Matrix3d::Identity();//<< 1, 0, 0, 0, 0, -1, 0, 1, 0; //TODO: read in from ros
}


void DepthEstimator::getSolverOptions()
{
  //TODO: decide what options to use and what can be configured in ros params
  solver_options_.minimizer_progress_to_stdout = false;
  solver_options_.max_solver_time_in_seconds = 10.0;
  solver_options_.max_num_iterations = 500;
  solver_options_.minimizer_type = ceres::TRUST_REGION;
  solver_options_.dense_linear_algebra_library_type = ceres::EIGEN;
  // solver_options_.line_search = false;
  solver_options_.linear_solver_type = ceres::SPARSE_SCHUR;
  solver_options_.preconditioner_type = ceres::JACOBI; //try identity and compare
  solver_options_.use_explicit_schur_complement = false;
  solver_options_.max_linear_solver_iterations = 500;
}


void DepthEstimator::featCallback(semi_dense_mapping::TrackedFeats msg)
{
  Matrix4d T_new = getTxMat(msg.new_pose, msg.header);
  poses_[msg.image_id] = T_new;
  // cout << msg.image_id << endl;
  if(poses_[msg.image_id](3,3) != 1.0)
  {
    ROS_ERROR("Tx is skrewed up!");
    cout << "T: " << T_new << endl << endl;
  }

  getMeasurements(msg.feats);

  current_frame_id_ = msg.image_id;
  calculateRelativePoses();

  cout << measurements_.size() << endl;
  int num{0};
  for(int i = 0; i < measurements_.size(); i++)
    num += measurements_[i].first.size();
  cout << num << endl;
  ceres::Problem problem;
  buildProblem(problem);
  solveProblem(problem);
  pubPointCloud(msg.header);
}

Matrix4d DepthEstimator::getTxMat(geometry_msgs::Pose pose, std_msgs::Header header)
{
  Matrix3d R = Quaterniond(pose.orientation.w, -pose.orientation.x, -pose.orientation.y, -pose.orientation.z).toRotationMatrix();
  Vector3d t;
  if(header.frame_id == "world")
  {
    Matrix3d R_ic = R_bc_ * R;
    R = R_ic;
  }
  t << pose.position.x, pose.position.y, pose.position.z;
  Matrix4d T = Matrix4d::Identity();
  T.block<3,3>(0,0) = R;
  T.block<3,1>(0,3) = -1.0*R*t;
  return T;
}

void DepthEstimator::getMeasurements(vector<semi_dense_mapping::FeatData> feats)
{
  Vector2d pt;
  vector<Vector2d> pts;
  vector<int> img_ids;
  measurements_.clear();
  oldest_covisible_frame_ = INT_MAX;
  for(auto feat : feats)
  {
    pts.clear();
    img_ids.clear();

    if(feat.img_ids.front() < oldest_covisible_frame_)
      oldest_covisible_frame_ = feat.img_ids.front();

    for(int i = 0; i < feat.norm_pts.size(); i++)
    {
      pt << feat.norm_pts[i].x, feat.norm_pts[i].y;
      pts.push_back(pt);
      img_ids.push_back(feat.img_ids[i]);
    }
    measurements_.push_back(make_pair(img_ids, pts));
  }
}

void DepthEstimator::calculateRelativePoses()
{
  Matrix4d current_pose = poses_[current_frame_id_];
  int frame_it = current_frame_id_ - 1;
  relative_poses_.clear();
  Matrix4d current_pose_inv = txInverse(current_pose);
  map<int, Matrix4d>::iterator poses_it;
  while(frame_it >= oldest_covisible_frame_)
  {
    poses_it = poses_.find(frame_it);
    if(poses_it != poses_.end())
    {
      relative_poses_[frame_it] = poses_it->second * current_pose_inv;
    }
    // relative_poses_[frame_it] = poses_[frame_it] * current_pose_inv;
    // if(relative_poses_[frame_it](3,3) != 1.0)
    // {
    //   ROS_ERROR("Tx is skrewed up!");
    //   cout << "Relative pose: " << relative_poses_[frame_it] << endl << endl;
    //   cout << "Pose: " << poses_[frame_it] << endl << endl;
    //   cout << "Current pose inv" << current_pose_inv << endl << endl;
    //   cout << "current id: " << current_frame_id_ << endl;
    //   cout << "frame it: " << frame_it << endl << endl;
    // }
    frame_it--;
  }
}

void DepthEstimator::buildProblem(ceres::Problem& problem)
{
  //TODO: make sure each point has at least two measurements (but how to maintain Lambda_ and visible_pts_ alignment?)
  Lambda_.clear();
  for(int i = 0; i < measurements_.size(); i++)
  {
    //TODO: find better initialization strategy
    double* lam = new double{1};
    Lambda_.push_back(lam);
  }

  map<int, Matrix4d>::iterator rel_pose_it;
  visible_pts_.clear();
  for(int i = 0; i < measurements_.size(); i++)
  {
    pair<vector<int>, vector<Vector2d>> tracked_pt = measurements_[i];
    Vector2d pic = tracked_pt.second.back();
    visible_pts_.push_back(pic);

    if(tracked_pt.first.back() != current_frame_id_)
      ROS_ERROR("Point in back of vector is not in current frame!");

    for(int j = 0; j < tracked_pt.first.size(); j++)
    {
      int cam_id = tracked_pt.first[j];
      rel_pose_it = relative_poses_.find(cam_id);
      if(cam_id == current_frame_id_ || rel_pose_it == relative_poses_.end())
        continue;

      Matrix4d T = rel_pose_it->second;
      Vector2d pij = tracked_pt.second[j];

      ceres::CostFunction* r_ij = new ReprojectionResidual(pic, pij, T, sqrt_W_, i);

      // problem.AddResidualBlock(r_ij, NULL, Lambda_[i]);
      problem.AddResidualBlock(r_ij, new ceres::HuberLoss(1.0), Lambda_[i]);
    }
  }
}

void DepthEstimator::solveProblem(ceres::Problem& problem)
{
  ceres::Solver::Summary summary;
  ceres::Solve(solver_options_, &problem, &summary);
  // cout << summary.FullReport() << endl;
}

Matrix4d DepthEstimator::txInverse(const Matrix4d T)
{
  Matrix4d T_inv = Matrix4d::Identity();
  Matrix3d R = T.block<3,3>(0,0);
  Vector3d t = T.block<3,1>(0,3);
  T_inv.block<3,3>(0,0) = R.transpose();
  T_inv.block<3,1>(0,3) = -1.0 * R.transpose() * t;
  return T_inv;
}

void DepthEstimator::pubPointCloud(const std_msgs::Header header)
{
  sensor_msgs::PointCloud pc, pw;

  pc.header.stamp = header.stamp;
  pc.header.frame_id = "camera";
  pw.header.stamp = header.stamp;
  pw.header.frame_id = "world";

  Matrix4d T_cw = txInverse(poses_[current_frame_id_]);
  // T_cw.block<3,3>(0,0) = T_cw.block<3,3>(0,0).transpose();
  for(int i = 0; i < visible_pts_.size(); i++)
  {
    double lambda = *Lambda_[i];
    if(lambda < 0.0 || lambda < 1/max_dist_ || lambda > 10) continue;

    geometry_msgs::Point32 pt_c, pt_w;
    Vector4d p_c;
    p_c << visible_pts_[i][0]/lambda, visible_pts_[i][1]/lambda, 1.0/lambda, 1.0;
    pt_c.x = p_c[0];
    pt_c.y = p_c[1];
    pt_c.z = p_c[2];

    Vector4d p_w = T_cw * p_c;
    pt_w.x = p_w[0];
    pt_w.y = p_w[1];
    pt_w.z = p_w[2];

    pc.points.push_back(pt_c);
    pw.points.push_back(pt_w);
  }
  cam_cloud_pub_.publish(pc);
  world_cloud_pub_.publish(pw);
}

} //namespace depth_estimator



int main(int argc, char **argv)
{
  ros::init(argc, argv, "depth_estimator");
  depth_estimator::DepthEstimator* de = new depth_estimator::DepthEstimator();

  ros::spin();

  return 0;
}