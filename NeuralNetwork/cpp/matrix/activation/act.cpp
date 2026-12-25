#include "act.hpp"

// activation functions
activation_fn get_activation_fn(activation_functions fn) {
  switch (fn) {
  case ACT_NONE_IDENTITY_LINEAR:
    return act_none;
  case ACT_RECTIFIED_LINEAR_UNIT:
    return act_relu;
  case ACT_LEAKY_RECTIFIED_LINEAR_UNIT:
    return act_leaky_relu;
  case ACT_PARAMETRIC_RECTIFIED_LINEAR_UNIT_01:
    return act_prelu_01;
  case ACT_EXPONENTIAL_LINEAR_UNIT:
    return act_elu;
  case ACT_SCALED_EXPONENTIAL_LINEAR_UNIT:
    return act_selu;
  case ACT_GAUSSIAN_ERROR_LINEAR_UNIT:
    return act_gelu;
  case ACT_SIGMOID_LINEAR_UNIT_SWISH:
    return act_silu;
  case ACT_MISH_SELF_REGULARIZED:
    return act_mish;
  case ACT_SOFTPLUS_SMOOTH_RELU:
    return act_softplus;
  case ACT_SOFTSIGN:
    return act_softsign;
  case ACT_LOGISTIC_SIGMOID:
    return act_sigmoid;
  case ACT_HARD_SIGMOID:
    return act_hard_sigmoid;
  case ACT_HYPERBOLIC_TANGENT:
    return act_tanh_fn;
  case ACT_HARD_HYPERBOLIC_TANGENT:
    return act_hard_tanh;
  case ACT_ARC_TANGENT:
    return act_arctan;
  case ACT_EXPONENTIAL_PLUS_UNIT:
    return act_expu;
  case ACT_BENT_IDENTITY:
    return act_bent_identity;
  case ACT_SINUSOID:
    return act_sinusoid;
  case ACT_CARDINAL_SINE_SINC:
    return act_sinc;
  case ACT_GAUSSIAN_RADIAL:
    return act_gaussian;
  case ACT_BINARY_HEAVISIDE_STEP:
    return act_binary_step;
  case ACT_THRESHOLD_STEP_05:
    return act_threshold_05;
  case ACT_ACTIVATION_COUNT:
  default:
    return act_none;
  }
}
double act_none(double input) { return input; }

double act_relu(double input) {
  if (input < 0.0) {
    return 0.0;
  }
  return input;
}

double act_leaky_relu(double input) {
  if (input < 0.0) {
    return input * LEAKY_ALPHA;
  }
  return input;
}

double act_prelu_01(double input) {
  if (input < 0.0) {
    return input * PRELU_ALPHA;
  }
  return input;
}

double act_elu(double input) {
  if (input < 0.0) {
    return ELU_ALPHA * (exp(input) - 1.0);
  }
  return input;
}

double act_selu(double input) {
  if (input > 0.0) {
    return SELU_SCALE * input;
  }
  return SELU_SCALE * SELU_ALPHA * (exp(input) - 1.0);
}

double act_sigmoid(double input) {
  if (input >= 0.0) {
    double z = exp(-input);
    return 1.0 / (1.0 + z);
  }
  double z = exp(input);
  return z / (1.0 + z);
}

double act_hard_sigmoid(double input) {
  double y = 0.2 * input + 0.5;
  if (y < 0.0)
    return 0.0;
  if (y > 1.0)
    return 1.0;
  return y;
}

double act_tanh_fn(double input) { return tanh(input); }

double act_hard_tanh(double input) {
  if (input < -1.0)
    return -1.0;
  if (input > 1.0)
    return 1.0;
  return input;
}

double act_softplus(double input) {
  if (input > 20.0)
    return input;
  if (input < -20.0)
    return exp(input);
  return log1p(exp(input));
}

double act_silu(double input) { return input * act_sigmoid(input); }

double act_mish(double input) { return input * tanh(act_softplus(input)); }

double act_softsign(double input) { return input / (1.0 + fabs(input)); }

double act_arctan(double input) { return atan(input); }

double act_expu(double input) {
  if (input < 0.0) {
    return exp(input);
  }
  return input + 1.0;
}

double act_bent_identity(double input) {
  return (sqrt(input * input + 1.0) - 1.0) * 0.5 + input;
}

double act_sinusoid(double input) { return sin(input); }

double act_sinc(double input) {
  if (fabs(input) < 1e-12) {
    return 1.0;
  }
  return sin(input) / input;
}

double act_gaussian(double input) { return exp(-(input * input)); }

double act_binary_step(double input) { return input >= 0.0 ? 1.0 : 0.0; }

double act_threshold_05(double input) { return input >= 0.5 ? 1.0 : 0.0; }

double act_gelu(double input) {
  const double k = 0.7978845608028654; // sqrt(2 / pi)
  return 0.5 * input *
         (1.0 + tanh(k * (input + 0.044715 * input * input * input)));
}
