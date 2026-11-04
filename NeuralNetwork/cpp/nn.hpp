#include <stdio.h>
#include <stdlib.h>
#include "../../helpers/helper.cpp"


typedef struct
{
  double *perceptron; // stored as an array
  int preceptron_count;
  double *weights;
  double *bias;
} _layer;

typedef struct
{
  _layer *layers; // stored as an array
  int layer_counts;
} neural_network;


neural_network create_neural_network(int layers, int *count_perception);

double *forward_pass(neural_network *neural_network, double *input);