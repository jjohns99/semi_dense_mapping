#ifndef REPROJECTION_RESIDUAL_H
#define REPROJECTION_RESIDUAL_H

#include <Eigen/Dense>
#include <cmath>
#include <ceres/ceres.h>
#include <iostream>

using namespace Eigen;
using namespace std;

namespace depth_estimator
{

class ReprojectionResidual : public ceres::SizedCostFunction<2, 1>
{
public:
  ReprojectionResidual(const Vector2d pic, const Vector2d pij, const Matrix4d T, const Matrix2d sqrt_w, const int param_number);
  virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const;

  const Vector2d pc;
  const Vector2d pj;
  const Matrix4d Tcj;
  const Matrix2d sqrt_W;
  const int param_num;
};

}//namespace depth_estimator

#endif //REPROJECTION_RESIDUAL_H