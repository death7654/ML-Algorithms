#include "nn.hpp"

neural_network* create_neural_network(int layers, int *count_perception, double **weights = nullptr, double **bias = nullptr)
{
    if (layers <= 0 || count_perception == nullptr)
    {
        return nullptr;
    }

    _layer *nn = (_layer *)malloc(sizeof(_layer) * layers);
    if (nn == nullptr) return nullptr;

    for (int i = 0; i < layers; i++)
    {
        int perceptron_count = count_perception[i];
        nn[i].perceptron_count = perceptron_count;
        nn[i].perceptron = nullptr; // Allocated during forward pass

        if (i == 0)
        {
            nn[i].weights = nullptr;
            nn[i].bias = nullptr;
        }
        else
        {
            int prev_count = count_perception[i - 1];
            int total_weights = perceptron_count * prev_count;

            // Weights allocation for dense connections
            if (weights != nullptr && weights[i] != nullptr)
            {
                nn[i].weights = weights[i];
            }
            else
            {
                nn[i].weights = (double *)malloc(sizeof(double) * total_weights);
                for (int j = 0; j < total_weights; j++)
                {
                    nn[i].weights[j] = ((double)random() / RAND_MAX) - 0.5; // Random init between -0.5 and 0.5
                }
            }

            // Bias allocation 
            if (bias != nullptr && bias[i] != nullptr)
            {
                nn[i].bias = bias[i];
            }
            else
            {
                nn[i].bias = (double *)malloc(sizeof(double) * perceptron_count);
                for (int j = 0; j < perceptron_count; j++)
                {
                    nn[i].bias[j] = ((double)rand() / RAND_MAX) - 0.5;
                }
            }
        }
    }

    neural_network *output = (neural_network *)malloc(sizeof(neural_network));
    if (output == nullptr) return nullptr;
    
    output->layers = nn;
    output->layer_counts = layers;

    return output;
}

double* forward_pass(neural_network *network, double *input)
{
    if (network == nullptr || input == nullptr) return nullptr;

    // Populate the input layer with raw input values
    _layer *l0 = &network->layers[0];
    l0->perceptron = (double *)malloc(sizeof(double) * l0->perceptron_count);
    for (int j = 0; j < l0->perceptron_count; j++)
    {
        l0->perceptron[j] = input[j];
    }

    // continue with hidden and output layers
    for (int i = 1; i < network->layer_counts; i++)
    {
        _layer *current_layer = &network->layers[i];
        _layer *previous_layer = &network->layers[i-1];

        int current_count = current_layer->perceptron_count;
        int previous_count = previous_layer->perceptron_count;

        current_layer->perceptron = (double *)malloc(sizeof(double) * current_count);

        // calculate layer values
        for(int j = 0; j < current_count; j++)
        {
          double perceptron_output = 0.0;

          // calcualte weight * input
          for(int z = 0; z < previous_count; z++)
          {
            perceptron_output += previous_layer->perceptron[z] * current_layer->weights[previous_count * j + z];
          }
          // add bias
          perceptron_output += current_layer->bias[j];

          current_layer->perceptron[j] = perceptron_output;
        }

    }

    // Return a pointer to the final layer's outputs
    return network->layers[network->layer_counts - 1].perceptron;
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
  double *output = forward_pass(&nn, input);
  printf("Output: ");
  for(int i = 0; i < count_perceptron[layers-1]; i++)
  {
    printf("%f", output[i]);
  }
  printf("\n");
  return 0;
}