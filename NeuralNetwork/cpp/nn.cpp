#include "nn.hpp"

neural_network* create_neural_network(int layers, int *count_perception, double **weights = nullptr, double **bias = nullptr)
{
  if(layers == 0 || count_perception == nullptr)
  {
    return nullptr;
  }

  bool premade_weights = weights != nullptr;
  bool premade_bias = bias != nullptr;

  _layer *nn = (_layer *)malloc(sizeof(_layer) * layers);

  for(int i = 0; i < layers; i++)
  {
    int perceptron_count = count_perception[i]; 
    double *current_weight = nullptr;
    double *current_bias = nullptr;

    if(premade_weights)
    {
      current_weight = weights[i];
    }
    else
    {
      current_weight = (double *)malloc(sizeof(double)*perceptron_count);
      for(int j = 0; j < perceptron_count; j++)
      {
        current_weight[j] = random();
      }
    }

    if(premade_bias)
    {
      current_bias = bias[i]; 
    } else
    {
      current_bias = (double *)malloc(sizeof(double)*perceptron_count);
      for(int j = 0; j < perceptron_count; j++)
      {
        current_bias[j] = random();
      }
    }

    int *layer = (int *)malloc(sizeof(int)*perceptron_count);

    nn[i].bias = current_bias;
    nn[i].weights = current_weight;
    nn[i].perceptron = layer;
  }

    neural_network *output = (neural_network *)malloc(sizeof(neural_network));    
    output->layers = nn;
    output->layer_counts = layers;
    return output;
}

double *forward_pass(neural_network *network, double *input)
{
  int layers = network->layer_counts;

  for(int i = 0; i < layers; i++)
  {

  }
}


int main(void)
{
  printf("Hello World\n");
  return 0;
}