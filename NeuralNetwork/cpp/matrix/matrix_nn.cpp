#include "matrix_nn.hpp"
#include <cmath>

network *create_nn_model(layer *layers, int num_layers) {
  network *model = (network *)malloc(sizeof(network));
  if(!model)
  {
    return nullptr;
  }

  model->layers = layers;
  model->num_layers = num_layers;

  return model;
}

int forward_pass(double **input, int *input_size, network *model) {
  int layer_cnt = model->num_layers;
  int current_layer_rows = 0;
  int current_layer_cols = 0;
  layer current_layer;

  double intermediate;
  for (int i = 0; i < layer_cnt; i++) {
    current_layer = model->layers[i];
    current_layer_rows = current_layer.num_inputs;
    current_layer_cols = current_layer.num_neurons;

    if (*input_size != current_layer_rows) {
      return INVALID_DIMENSIONS;
    }

    int status =
        matrix_multiply(input, 1, *input_size, current_layer.weights,
                        current_layer.num_inputs, current_layer.num_neurons);

    if (status != NO_ERROR) {
      return status;
    }

    activation_fn act = get_activation_fn(current_layer.fn);
    *input_size = current_layer_cols;
    for (int j = 0; j < current_layer_cols; j++) {
      double intermediate = (*input)[j];
      if (current_layer.bias != NULL) {
        intermediate += current_layer.bias[j];
      }
      (*input)[j] = act(intermediate);
    }
  }

  return NO_ERROR;
}

// helpers

int matrix_multiply(double **m1, int m1_rows, int m1_cols, double *m2,
                    int m2_rows, int m2_cols) {
  if (m1 == NULL || *m1 == NULL || m2 == NULL) {
    return INVALID_DIMENSIONS;
  }

  // m1 must be 1 x n, n must match m2_rows, and all sizes must be positive
  if (m1_rows != 1 || m1_cols != m2_rows || m1_cols <= 0 || m2_cols <= 0) {
    return INVALID_DIMENSIONS;
  }

  // Zero-initialized 1 x m2_cols result
  double *m3 = (double *)calloc((size_t)m2_cols, sizeof(double));
  if (m3 == NULL) {
    return UNABLE_TO_ALLOCATE;
  }

  // Row-major traversal: reads m2 sequentially
  for (int k = 0; k < m1_cols; k++) {
    const double x = (*m1)[k];
    const double *row = m2 + (size_t)k * m2_cols;
    for (int j = 0; j < m2_cols; j++) {
      m3[j] += x * row[j];
    }
  }

  // Replace the caller's buffer with the result
  free(*m1);
  *m1 = m3;

  return NO_ERROR;
}

void free_nn_model(network *model) {
  if (!model)
    return;
  free(model);
}

// activation functions
static activation_fn get_activation_fn(activation_functions fn) {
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

int main(void) {
  // Layer 0: 3 x 4 (contiguous row-major)
  double w0[3 * 4] = {0.25,  -0.40, 0.15, 0.30,  -0.20, 0.35,
                      -0.50, 0.10,  0.45, -0.15, 0.25,  -0.35};
  double b0[4] = {0.01, -0.02, 0.03, 0.00};

  // Layer 1: 4 x 4
  double w1[4 * 4] = {0.30, -0.25, 0.20,  -0.15, -0.10, 0.40,  -0.30, 0.25,
                      0.35, 0.15,  -0.20, -0.40, -0.25, -0.35, 0.30,  0.20};
  double b1[4] = {0.02, 0.01, -0.01, 0.02};

  // Layer 2: 4 x 3
  double w2[4 * 3] = {0.40, -0.30, 0.15,  -0.20, 0.25, 0.35,
                      0.10, -0.45, -0.15, -0.35, 0.20, 0.30};
  double b2[3] = {0.00, 0.02, -0.02};

  // Layer 3: 3 x 2
  double w3[3 * 2] = {0.50, -0.35, -0.25, 0.45, 0.30, -0.20};
  double b3[2] = {0.01, -0.01};

  // Layer 4: 2 x 1
  double w4[2 * 1] = {0.60, -0.45};
  double b4[1] = {0.05};

  layer layers[LAYER_CNT] = {{w0, b0, 3, 4, ACT_RECTIFIED_LINEAR_UNIT},
                             {w1, b1, 4, 4, ACT_RECTIFIED_LINEAR_UNIT},
                             {w2, b2, 4, 3, ACT_RECTIFIED_LINEAR_UNIT},
                             {w3, b3, 3, 2, ACT_RECTIFIED_LINEAR_UNIT},
                             {w4, b4, 2, 1, ACT_LOGISTIC_SIGMOID}};

  network *model = create_nn_model(layers, LAYER_CNT);
  if (!model) {
    fprintf(stderr, "Failed to create neural network model.\n");
    return UNABLE_TO_ALLOCATE;
  }

  int input_size = layers[0].num_inputs;
  double sample_row[3] = {0.5, -0.2, 0.8};

  double *buf = (double *)malloc((size_t)input_size * sizeof(double));
  if (!buf) {
    free_nn_model(model);
    return UNABLE_TO_ALLOCATE;
  }

  memcpy(buf, sample_row, (size_t)input_size * sizeof(double));
  double *input[1] = {buf};

  int status = forward_pass(input, &input_size, model);
  if (status != NO_ERROR) {
    fprintf(stderr, "Forward pass failed with error code: %d\n", status);
    free(input[0]);
    free_nn_model(model);
    return status;
  }

  printf("Output (%d): ", input_size);
  for (int i = 0; i < input_size; i++) {
    printf("%lf ", input[0][i]);
  }
  printf("\n");

  free(input[0]);
  free_nn_model(model);
  return NO_ERROR;
}
