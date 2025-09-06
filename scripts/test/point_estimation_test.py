#/usr/env/python3

import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append('..')
import utils.transforms as tx
from depth_estimator import DepthEstimator
from utils.slam_visualizer import visualize

K = np.array([[600., 0., 320.],
          [0., 600., 240.],
          [0., 0., 1.]])

#homogeneous 3d points in world frame
world_pts = np.array([[0, 2, 10, 1], [0, 0, 20, 1], [0, 0, 30, 1]]).T

poses = []

# R = tx.euler2rot(*np.radians([0, 30, 0]))
# poses.append(np.block([[R, -R @ np.array([[-1.0, 0, 0]]).T], [np.zeros((1,3)), 1]]))
R = tx.euler2rot(*np.radians([-30, 15, 0]))
poses.append(np.block([[R, -R @ np.array([[-1.0, 0.0, 5]]).T], [np.zeros((1,3)), 1]]))
R = tx.euler2rot(*np.radians([-15, 20, 0]))
poses.append(np.block([[R, -R @ np.array([[ -0.5, 0.0, 0]]).T], [np.zeros((1,3)), 1]]))
R = tx.euler2rot(*np.radians([0, 0, 0]))
poses.append(np.block([[R, -R @ np.array([[ 0, 0, 0]]).T], [np.zeros((1,3)), 1]]))

pixel_stdev = 0.0
views = []
for pose in poses:
    proj = K @ (pose @ world_pts)[:3, :]
    proj /= proj[2,:]
    proj += np.array([[pixel_stdev, pixel_stdev, 0.0]]).T * np.random.randn(*proj.shape)
    views.append(proj)

depth_estimator = DepthEstimator(K, pixel_stdev, pts_normed=False)
depth_estimator.new_poses([(pose, i) for i, pose in enumerate(poses)])
depth_estimator.calculate_relative_poses(len(poses)-1, 0)

measurements = []
for i in range(world_pts.shape[1]):
    d = {}
    for j in range(len(poses)):
        d[j] = views[j][:2, i]
    measurements.append(d)

depth_estimator.new_measurements(measurements)

depth_estimator.build_problem()
Lam = depth_estimator.solve()
print(Lam)
pts_hat = tx.tx_inverse(poses[-1])[:3,:] @ np.block([[(1.0/Lam) * (np.linalg.inv(K) @ views[-1])], [np.ones((1,world_pts.shape[1]))]])

print('Point Error: ', world_pts[:3,:] - pts_hat)

visualize(poses, world_pts[:3,:], pts_hat)

