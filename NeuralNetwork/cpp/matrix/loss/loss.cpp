#include "loss.hpp"

static double clamp_prob(double p) {
  const double eps = 1e-15;
  if (p < eps) return eps;
  if (p > 1.0 - eps) return 1.0 - eps;
  return p;
}

double loss_mean_squared_error(const double *pred, const double *target, int n) {
  if (!pred || !target || n <= 0) return 0.0;
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    double diff = pred[i] - target[i];
    sum += diff * diff;
  }
  return sum / (double)n;
}

double loss_mean_absolute_error(const double *pred, const double *target, int n) {
  if (!pred || !target || n <= 0) return 0.0;
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    sum += std::fabs(pred[i] - target[i]);
  }
  return sum / (double)n;
}

double loss_huber_smooth_l1(const double *pred, const double *target, int n) {
  if (!pred || !target || n <= 0) return 0.0;
  const double delta = LOSS_HUBER_DELTA;
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    double err = pred[i] - target[i];
    double abs_err = std::fabs(err);
    if (abs_err <= delta) {
      sum += 0.5 * err * err;
    } else {
      sum += delta * (abs_err - 0.5 * delta);
    }
  }
  return sum / (double)n;
}

double loss_binary_cross_entropy(const double *pred, const double *target, int n) {
  if (!pred || !target || n <= 0) return 0.0;
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    double p = clamp_prob(pred[i]);
    double y = target[i];
    sum += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
  }
  return sum / (double)n;
}

void loss_grad_mean_squared_error(const double *pred, const double *target,
                                  double *grad_out, int n) {
  if (!pred || !target || !grad_out || n <= 0) return;
  double scale = 2.0 / (double)n;
  for (int i = 0; i < n; i++) {
    grad_out[i] = scale * (pred[i] - target[i]);
  }
}

void loss_grad_mean_absolute_error(const double *pred, const double *target,
                                  double *grad_out, int n) {
  if (!pred || !target || !grad_out || n <= 0) return;
  double scale = 1.0 / (double)n;
  for (int i = 0; i < n; i++) {
    double diff = pred[i] - target[i];
    if (diff > 0.0) grad_out[i] = scale;
    else if (diff < 0.0) grad_out[i] = -scale;
    else grad_out[i] = 0.0;
  }
}

void loss_grad_huber_smooth_l1(const double *pred, const double *target,
                               double *grad_out, int n) {
  if (!pred || !target || !grad_out || n <= 0) return;
  const double delta = LOSS_HUBER_DELTA;
  double scale = 1.0 / (double)n;
  for (int i = 0; i < n; i++) {
    double err = pred[i] - target[i];
    if (std::fabs(err) <= delta) {
      grad_out[i] = scale * err;
    } else {
      grad_out[i] = scale * delta * (err > 0.0 ? 1.0 : -1.0);
    }
  }
}

void loss_grad_binary_cross_entropy(const double *pred, const double *target,
                                   double *grad_out, int n) {
  if (!pred || !target || !grad_out || n <= 0) return;
  double scale = 1.0 / (double)n;
  for (int i = 0; i < n; i++) {
    double p = clamp_prob(pred[i]);
    double y = target[i];
    grad_out[i] = scale * (-y / p + (1.0 - y) / (1.0 - p));
  }
}

loss_fn get_loss_fn(loss_functions fn) {
  switch (fn) {
    case LOSS_MEAN_SQUARED_ERROR:  return loss_mean_squared_error;
    case LOSS_MEAN_ABSOLUTE_ERROR: return loss_mean_absolute_error;
    case LOSS_HUBER_SMOOTH_L1:     return loss_huber_smooth_l1;
    case LOSS_BINARY_CROSS_ENTROPY: return loss_binary_cross_entropy;
    default:                       return loss_mean_squared_error;
  }
}

loss_grad_fn get_loss_grad_fn(loss_functions fn) {
  switch (fn) {
    case LOSS_MEAN_SQUARED_ERROR:  return loss_grad_mean_squared_error;
    case LOSS_MEAN_ABSOLUTE_ERROR: return loss_grad_mean_absolute_error;
    case LOSS_HUBER_SMOOTH_L1:     return loss_grad_huber_smooth_l1;
    case LOSS_BINARY_CROSS_ENTROPY: return loss_grad_binary_cross_entropy;
    default:                       return loss_grad_mean_squared_error;
  }
}
