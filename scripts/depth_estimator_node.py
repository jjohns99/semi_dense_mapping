#!/usr/bin/env python3

import numpy as np
import rospy

from semi_dense_mapping.msg import FeatData
from semi_dense_mapping.msg import TrackedFeats
from sensor_msgs.msg import PointCloud
from geometry_msgs.msg import Point32

from depth_estimator import DepthEstimator
import utils.transforms as tx

class DepthEstimatorNode:
    def __init__(self):
        rospy.Subscriber("tracked_features", TrackedFeats, self.features_callback, queue_size=10)
        self.worldcloud_pub = rospy.Publisher("/depth_estimator/worldcloud", PointCloud, queue_size=1)

        self.get_camera_info()

        self.depth_estimator = DepthEstimator(self.K, self.pix_stdev, pts_normed=True)

    def get_camera_info(self):
        k1 = rospy.get_param('distortion_parameters/k1', 0.0)
        k2 = rospy.get_param('distortion_parameters/k2', 0.0)
        p1 = rospy.get_param('distortion_parameters/p1', 0.0)
        p2 = rospy.get_param('distortion_parameters/p2', 0.0)

        fx = rospy.get_param('projection_parameters/fx', 600.0)
        fy = rospy.get_param('projection_parameters/fy', 600.0)
        cx = rospy.get_param('projection_parameters/cx', 320.0)
        cy = rospy.get_param('projection_parameters/cy', 240.0)

        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0.0, 0.0, 1.0]])
        self.K_inv = np.linalg.inv(self.K)

        self.R_bc = np.array(rospy.get_param('body2camRotation')).reshape(3,3)

        x_stdev = rospy.get_param("/depth_estimator/x_stdev", 1.0)
        y_stdev = rospy.get_param("/depth_estimator/y_stdev", 1.0)
        self.pix_stdev = np.array([x_stdev, y_stdev])

    def run(self):
        rospy.spin()

    def features_callback(self, feats_msg):
        self.T_new = self.extract_transform(feats_msg.new_pose, feats_msg.header)
        self.depth_estimator.new_poses([(self.T_new, feats_msg.image_id)])

        self.meas = self.extract_measurements(feats_msg.feats)
        self.depth_estimator.new_measurements(self.meas)

        self.current_frame_id = feats_msg.image_id
        self.depth_estimator.calculate_relative_poses(self.current_frame_id, self.oldest_visible_frame)

        self.depth_estimator.build_problem()
        self.Lam = self.depth_estimator.solve()

        self.publish_point_cloud(feats_msg.header)



    def extract_transform(self, new_pose, header):
        R = tx.quat2rot(np.array([new_pose.orientation.w, new_pose.orientation.x, new_pose.orientation.y, new_pose.orientation.z]))
        if header.frame_id == "world":
            R = self.R_bc @ R
        t = np.array([[new_pose.position.x, new_pose.position.y, new_pose.position.z]]).T
        T = np.block([[R, -R @ t], [np.zeros((1,3)), 1.0]])
        return T

    def extract_measurements(self, feats):
        new_pts = []
        oldest_visible_frame = np.inf
        for feat in feats:
            if oldest_visible_frame > feat.img_ids[0]:
                oldest_visible_frame = feat.img_ids[0]

            new_pts.append(dict(zip(feat.img_ids, [np.array([pt.x, pt.y]) for pt in feat.norm_pts])))

        self.oldest_visible_frame = oldest_visible_frame
        return new_pts

    def publish_point_cloud(self, header):
        worldcloud_msg = PointCloud()
        worldcloud_msg.header.frame_id = "world"
        worldcloud_msg.header.stamp = header.stamp

        T_cw = tx.tx_inverse(self.T_new)
        for i, meas in enumerate(self.meas):
            inv_depth = self.Lam[i]
            pt_c = 1/inv_depth * np.block([meas[self.current_frame_id], 1])
            pt_w = (T_cw @ np.block([pt_c, 1]))[:3]

            pt_msg = Point32(*pt_w)
            worldcloud_msg.points.append(pt_msg)

        self.worldcloud_pub.publish(worldcloud_msg)





if __name__ == '__main__':
    rospy.init_node('depth_estimator_node', anonymous=True)
    try:
        ros_node = DepthEstimatorNode()
        ros_node.run()
    except rospy.ROSInterruptException:
        pass