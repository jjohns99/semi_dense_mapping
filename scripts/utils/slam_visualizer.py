import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import sys
sys.path.append('..')
import utils.transforms as tx

def visualize(poses, pts, pts_hat):
    ax = plt.axes(projection='3d')
    ax.scatter(pts[0,:], pts[1,:], pts[2,:], c='green')
    ax.scatter(pts_hat[0,:], pts_hat[1,:], pts_hat[2,:], c='red')
    
    #correct bad plot scaling
    max_abs_pt = 1.1 * max(np.max(np.abs(pts)), np.max(np.abs(pts_hat)), np.max(np.abs(np.array(poses)[:,:3,3])))
    correct_scale_pts = np.array([[ max_abs_pt,  max_abs_pt,  max_abs_pt],
                                  [ max_abs_pt,  max_abs_pt, -max_abs_pt],
                                  [ max_abs_pt, -max_abs_pt,  max_abs_pt],
                                  [ max_abs_pt, -max_abs_pt, -max_abs_pt],
                                  [-max_abs_pt,  max_abs_pt,  max_abs_pt],
                                  [-max_abs_pt,  max_abs_pt, -max_abs_pt],
                                  [-max_abs_pt, -max_abs_pt,  max_abs_pt],
                                  [-max_abs_pt, -max_abs_pt, -max_abs_pt]]).T
    ax.scatter(correct_scale_pts[0,:], correct_scale_pts[1,:], correct_scale_pts[2,:], alpha=0)

    for pose in poses:
        ax.add_collection3d(find_camera_points(pose))

    plt.show()

def find_camera_points(pose):
    pts = np.array([[0, 0, 0, 1],
                    [-1, -0.5, 0.5, 1],
                    [-1, 0.5, 0.5, 1],
                    [1, -0.5, 0.5, 1],
                    [1, 0.5, 0.5, 1]]).T
    pts = (tx.tx_inverse(pose) @ pts)[:3,:].T.tolist()

    verts = [[pts[0], pts[1], pts[2]],
            [pts[0], pts[2], pts[4]],
            [pts[0], pts[4], pts[3]],
            [pts[0], pts[1], pts[3]],
            [pts[1], pts[2], pts[4], pts[3]]]

    return Poly3DCollection(verts, facecolor=(0,0,1,0.5), linewidth=2, edgecolor=(0,0,0))