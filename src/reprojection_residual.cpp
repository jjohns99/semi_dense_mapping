#include "reprojection_residual.h"

namespace depth_estimator
{

ReprojectionResidual::ReprojectionResidual(const Vector2d pic, const Vector2d pij, const Matrix4d T, const Matrix2d sqrt_w, const int param_number) :
  pc(pic),
  pj(pij),
  Tcj(T),
  sqrt_W(sqrt_w),
  param_num(param_number)
{}

bool ReprojectionResidual::Evaluate(double const *const *parameters, double *residuals, double **jacobians) const
{
  double lambda = parameters[0][0];
  Vector4d p4d, p4d_T;
  p4d << pc[0]/lambda, pc[1]/lambda, 1.0/lambda, 1;
  p4d_T = Tcj * p4d;
  Vector2d r, pj_p;
  pj_p << p4d_T[0]/p4d_T[2], p4d_T[1]/p4d_T[2];
  r = sqrt_W * (pj - pj_p);
  residuals[0] = r[0];
  residuals[1] = r[1];

  if (jacobians != NULL && jacobians[0] != NULL)
  {
    MatrixXd dpi_dp(2,4);
    dpi_dp << 1.0/p4d_T[2], 0.0, -p4d_T[0]/pow(p4d_T[2], 2), 0.0,
              0.0, 1.0/p4d_T[2], -p4d_T[1]/pow(p4d_T[2], 2), 0.0;
    Vector4d tmp;
    tmp << -pc[0]/pow(lambda, 2), -pc[1]/pow(lambda, 2), -1.0/pow(lambda, 2), 0.0;
    Vector4d dp_dlambda = Tcj * tmp;
    Vector2d jac = sqrt_W * (-1.0 * dpi_dp * dp_dlambda);
    jacobians[0][0] = jac[0];
    jacobians[0][1] = jac[1];
  }
  return true;
}

}//namespace depth_estimator