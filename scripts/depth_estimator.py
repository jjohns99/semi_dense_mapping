#/usr/env/python3

import numpy as np
import utils.transforms as tx
from utils.reprojection_residual import ReprojectionResidual

class DepthEstimator:
    def __init__(self, K, pix_stdev, pts_normed=False):
        self.K = K
        self.K_inv = np.linalg.inv(K)
        self.pts_normed = pts_normed

        #TODO: figure out W!
        # print(self.K_inv.T @ np.diag([pix_stdev, pix_stdev, 0]) @ self.K_inv)
        self.norm_pix_stdev = pix_stdev

        self.poses = {}
        self.relative_poses = {}
        
        self.residual_objects = []

    #poses is a list of tuples, (pose, img_id)
    def new_poses(self, poses):
        for pose in poses:
            self.poses[pose[1]] = pose[0]

    #takes list of points. Each point is a dict with views indexed by associated img_ids
    def new_measurements(self, points):
        self.measurements = points

    def calculate_relative_poses(self, current_id, oldest_visible_id):
        self.relative_poses.clear()
        self.current_img_id = current_id
        current_pose = self.poses[current_id]
        current_pose_inv = tx.tx_inverse(current_pose)
        ctr = current_id - 1
        while ctr >= oldest_visible_id:
            if ctr in self.poses:
                self.relative_poses[ctr] = self.poses[ctr] @ current_pose_inv
            ctr -= 1
    
    def build_problem(self):
        self.residual_objects.clear()
        for point in self.measurements:
            pt_c = point[self.current_img_id]
            if not self.pts_normed:
                pt_c = (self.K_inv @ np.block([pt_c, 1]))[:2]
            point_residual_objects = []
            for img_id, pt_j in point.items():
                if img_id == self.current_img_id or img_id not in self.poses:
                    continue

                if not self.pts_normed:
                    pt_j = (self.K_inv @ np.block([pt_j, 1]))[:2]

                point_residual_objects.append(ReprojectionResidual(self.relative_poses[img_id], 
                        pt_c, pt_j))
            
            if len(point_residual_objects):
                self.residual_objects.append(point_residual_objects)

    def solve(self):
        num_points = len(self.residual_objects)
        num_residuals = 2*sum(len(l) for l in self.residual_objects)

        r = np.zeros(num_residuals)
        J = np.zeros((num_residuals, num_points))
        W = np.eye(num_residuals)

        Lam = 0.001 * np.ones(num_points)

        #TODO: move these to init
        max_iterations = 10
        min_delta = 1e-8

        term_crit_reached = False
        cnt = 0
        while not term_crit_reached:
            row = 0
            for i, point in enumerate(self.residual_objects):
                for j, residual_obj in enumerate(point):
                    res, jac = residual_obj.evaluate(Lam[i])
                    r[row:row+2] = res
                    J[row:row+2, [i]] = jac
                    row += 2
            
            d_Lam = -np.diag(1.0/np.sum(J.T @ W @ J, axis=0)) @ J.T @ W @ r
            # print(d_Lam)
            Lam += d_Lam
            cnt += 1
            
            if np.linalg.norm(d_Lam) < min_delta or cnt >= max_iterations:
                term_crit_reached = True
        print(Lam)
        
        return Lam





