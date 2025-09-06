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

def quat2rot(quaternion):
    q0 = quaternion.item(0)
    qbar = quaternion[1:].reshape(-1)

    R = np.eye(3) + 2*q0*hat(qbar) + 2*(hat(qbar)@hat(qbar))

    return R

def hat(omega):
    """
    vector to skew symmetric matrix associated with cross product
    """
    a = omega.item(0)
    b = omega.item(1)
    c = omega.item(2)

    omega_hat = np.array([[0, -c, b],
                          [c, 0, -a],
                          [-b, a, 0]])
    return omega_hat

def vee(mat3):
    """Create vec3 from skew-symmetric matrix mat3"""
    return np.array([mat3[2,1], mat3[0,2], mat3[1,0]])

def tx_inverse(T):
	R = T[:3,:3]
	t = T[:3, [3]]
	return np.block([[R.T, -R.T @ t], [np.zeros((1,3)), 1]])