#pragma once

#include "../common.h"

#ifndef LEAKY_ALPHA
#define LEAKY_ALPHA 0.01
#endif

#ifndef PRELU_ALPHA
#define PRELU_ALPHA 0.1
#endif

#ifndef ELU_ALPHA
#define ELU_ALPHA 1.0
#endif

#ifndef SELU_SCALE
#define SELU_SCALE 1.0507009873554805
#endif

#ifndef SELU_ALPHA
#define SELU_ALPHA 1.6732632423543772
#endif

#ifndef LAYER_CNT
#define LAYER_CNT 5
#endif

typedef double (*activation_fn)(double);

typedef enum _activation_functions {
    ACT_NONE_IDENTITY_LINEAR = 0,
    ACT_RECTIFIED_LINEAR_UNIT,
    ACT_LEAKY_RECTIFIED_LINEAR_UNIT,
    ACT_PARAMETRIC_RECTIFIED_LINEAR_UNIT_01,
    ACT_EXPONENTIAL_LINEAR_UNIT,
    ACT_SCALED_EXPONENTIAL_LINEAR_UNIT,
    ACT_GAUSSIAN_ERROR_LINEAR_UNIT,
    ACT_SIGMOID_LINEAR_UNIT_SWISH,
    ACT_MISH_SELF_REGULARIZED,
    ACT_SOFTPLUS_SMOOTH_RELU,
    ACT_SOFTSIGN,
    ACT_LOGISTIC_SIGMOID,
    ACT_HARD_SIGMOID,
    ACT_HYPERBOLIC_TANGENT,
    ACT_HARD_HYPERBOLIC_TANGENT,
    ACT_ARC_TANGENT,
    ACT_EXPONENTIAL_PLUS_UNIT,
    ACT_BENT_IDENTITY,
    ACT_SINUSOID,
    ACT_CARDINAL_SINE_SINC,
    ACT_GAUSSIAN_RADIAL,
    ACT_BINARY_HEAVISIDE_STEP,
    ACT_THRESHOLD_STEP_05,
    ACT_ACTIVATION_COUNT
} activation_functions;

activation_fn get_activation_fn(activation_functions fn);

// activation functions
double act_none(double input);
double act_relu(double input);
double act_leaky_relu(double input);
double act_prelu_01(double input);
double act_elu(double input);
double act_selu(double input);
double act_gelu(double input);
double act_silu(double input);
double act_mish(double input);
double act_softplus(double input);
double act_softsign(double input);
double act_sigmoid(double input);
double act_hard_sigmoid(double input);
double act_tanh_fn(double input);
double act_hard_tanh(double input);
double act_arctan(double input);
double act_expu(double input);
double act_bent_identity(double input);
double act_sinusoid(double input);
double act_sinc(double input);
double act_gaussian(double input);
double act_binary_step(double input);
double act_threshold_05(double input);