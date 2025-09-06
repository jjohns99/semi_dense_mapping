#/usr/env/python3
import numpy as np

class ReprojectionResidual:
    def __init__(self, T_cj, p_c, p_j):
        self.T_cj = T_cj
        self.p_c = p_c
        self.p_j = p_j

    def evaluate(self, inv_depth):
        P_j_repr = self.T_cj @ np.block([self.p_c/inv_depth, 1.0/inv_depth, 1.0])

        res = self.p_j - P_j_repr[:2]/P_j_repr[2]

        dpi_dp = np.array([[1/P_j_repr.item(2), 0, -P_j_repr.item(0)/P_j_repr.item(2)**2, 0],
                [0, 1/P_j_repr.item(2), -P_j_repr.item(1)/P_j_repr.item(2)**2, 0]])
        dp_dlam = self.T_cj @ np.array([[-self.p_c.item(0)/inv_depth**2], [-self.p_c.item(1)/inv_depth**2], [-1/inv_depth**2], [0]])
        jac = -dpi_dp @ dp_dlam

        return res, jac
