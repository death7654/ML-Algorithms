#include "nn.hpp"

neural_network *create_neural_network(int layers, int *count_perception, double **weights = nullptr, double **bias = nullptr)
{
  if (layers == 0 || count_perception == nullptr)
  {
    return nullptr;
  }

  bool premade_weights = weights != nullptr;
  bool premade_bias = bias != nullptr;

  _layer *nn = (_layer *)malloc(sizeof(_layer) * layers);

  for (int i = 0; i < layers; i++)
  {
    int perceptron_count = count_perception[i];
    double *current_weight = nullptr;
    double *current_bias = nullptr;

    if (premade_weights)
    {
      current_weight = weights[i];
    }
    else
    {
      current_weight = (double *)malloc(sizeof(double) * perceptron_count);
      for (int j = 0; j < perceptron_count; j++)
      {
        current_weight[j] = random();
      }
    }

    if (premade_bias)
    {
      current_bias = bias[i];
    }
    else
    {
      current_bias = (double *)malloc(sizeof(double) * perceptron_count);
      for (int j = 0; j < perceptron_count; j++)
      {
        current_bias[j] = random();
      }
    }

    double *layer = (double *)malloc(sizeof(double) * perceptron_count);

    nn[i].bias = current_bias;
    nn[i].weights = current_weight;
    nn[i].perceptron = layer;
    nn[i].preceptron_count = perceptron_count;
  }

  neural_network *output = (neural_network *)malloc(sizeof(neural_network));
  output->layers = nn;
  output->layer_counts = layers;
  return output;
}

double *forward_pass(neural_network *network, double *input, int input_size)
{
  int layers = network->layer_counts;
  double *current_vals = input;
  int current_size = input_size;
  for (int i = 0; i < layers; i++)
  {
    _layer *current_l = &network->layers[i];

    double *current_weights = current_l->weights;
    double *current_bias = current_l->bias;
    int num_perceptron = current_l->preceptron_count; // Retrieved from struct

    for (int j = 0; j < num_perceptron; j++)
    {
      double perceptron_output = 0.0;

      for (int z = 0; z < current_size; z++)
      {
        perceptron_output += current_vals[z] * current_weights[j * current_size + z];
      }

      perceptron_output += current_bias[j];
      current_l->perceptron[j] = perceptron_output;
    }

    current_vals = current_l->perceptron;
    current_size = num_perceptron;
  }

  return current_vals;
}

int main(void)
{
  int layers = 3;
  int count_perceptron[] = {2, 3, 1};

  double layer0_weights[] = {0.5, -0.2};
  double layer1_weights[] = {0.1, 0.4, -0.3};
  double layer2_weights[] = {0.8};
  double *weights[] = {layer0_weights, layer1_weights, layer2_weights};

  double layer0_bias[] = {0.0, 0.0};
  double layer1_bias[] = {0.1, -0.1, 0.2};
  double layer2_bias[] = {-0.5};
  double *bias[] = {layer0_bias, layer1_bias, layer2_bias};

  neural_network nn = *create_neural_network(layers, count_perceptron, weights, bias);

  double input[] = {1.0, 2.0};
  double *output = forward_pass(&nn, input, 2);
  printf("Output: ");
  for(int i = 0; i < count_perceptron[layers-1]; i++)
  {
    printf("%f", output[i]);
  }
  printf("\n");
  return 0;
}