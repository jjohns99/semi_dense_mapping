#/usr/env/python3

import numpy as np

def euler2rot(phi, theta, psi):
    R_phi = np.array([[1, 0, 0],
        [0, np.cos(phi), np.sin(phi)],
        [0, -np.sin(phi), np.cos(phi)]])

    R_theta = np.array([[np.cos(theta), 0, -np.sin(theta)],
        [0, 1, 0],
        [np.sin(theta), 0, np.cos(theta)]])

    R_psi = np.array([[np.cos(psi), np.sin(psi), 0],
        [-np.sin(psi), np.cos(psi), 0],
        [0, 0, 1]])

    return R_phi @ R_theta @ R_psi

print(euler2rot(*np.radians([-90, 0, 0])))


R_Ii = euler2rot(*np.radians([0, 45, 0]))
R_Ij = euler2rot(*np.radians([30, 60, 80]))

t_Ii = np.array([[0., 0., 0.]]).T
t_Ij = np.array([[0., 0., 0.]]).T

P = np.array([[10., 0., 10.]]).T

K = np.array([[600., 0., 320.],
        [0., 600., 240.],
        [0., 0., 1.]])

p_i = K @ np.block([R_Ii, -R_Ii@t_Ii]) @ np.block([[P],[1]])
p_i = p_i/p_i[2]
print(p_i)

p_j = K @ np.block([R_Ij, -R_Ij@t_Ij]) @ np.block([[P],[1]])
p_j = p_j/p_j[2]
print(p_j)

p_j_comp = K @ R_Ii @ R_Ij.T @ np.linalg.inv(K) @ p_j
p_j_comp = p_j_comp/p_j_comp[2]
print(p_j_comp)
