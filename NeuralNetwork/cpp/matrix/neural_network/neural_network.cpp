#include "neural_network.hpp"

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

