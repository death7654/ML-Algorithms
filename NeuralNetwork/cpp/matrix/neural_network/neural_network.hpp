#pragma once

#include "../common.h"
#include "../activation/act.hpp"
#include "../loss/loss.hpp"

typedef enum _err
{
  NO_ERROR = 0,
  INVALID_DIMENSIONS = -1,
  UNABLE_TO_ALLOCATE = -2,
} error;

typedef struct _layer
{
  double *weights;
  double *bias;
  int num_inputs; // rows
  int num_neurons; // cols
  activation_functions fn;
} layer;

typedef struct _network
{
  layer *layers; // store weights as a matrix for matrix multiplication
  double **bias; // store biases as an array
  int num_layers; // store the number of layers
} network;

network* create_nn_model(layer * layers, int num_layers);
int forward_pass(double **input, int *input_size, network* model);

// helpers
int matrix_multiply(double **m1, int m1_rows, int m1_cols, double *m2, int m2_rows, int m2_cols);
void free_nn_model(network *model);