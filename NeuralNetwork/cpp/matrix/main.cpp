#include "common.h"
#include "activation/act.hpp"
#include "loss/loss.hpp"
#include "neural_network/neural_network.hpp"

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