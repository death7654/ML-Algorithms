#include "../../helpers/helper.cpp"
#include <stdlib.h>

const int iterations = 100000;
const double learning_rate = 0.5;

/*
  - This function implements batch gradient batch linear regression
  - batch indicates that it reads though all the rows and updates the weights based on each and every row
  - Algorithm (repeated per iteration)
    - initailize iteration weights to 0, same size as coeffs or the number of dimensions
    - for every row
      - set error, and total to 0
      - set target to the last column of the dataset which is assumed to be labeled target
      - using the coef weights, calculate the value using the data found in the dataset
      - add coef[0] to total, as it is a constant and we dont want our data set affected by it, 
        it is essentially an extra varaible of which we added
      - set error = target - total
      - update iter_weights[0] by adding error, and as it is a varaible of which we added, we do not need to involve the dataset
      - update the iter_weights, where for each element from index 1, iter_weights[i] =  iter_weights[i] + (dataset_value * error)
    - Update the original weights where thetaj = thetaj + (learning_rate * 1/rows * iter_weights[j]), the rows are so that we dont add 20, its an average change

*/
std::vector<double> batch_gradient_decenst(std::vector<double> coef, std::vector<std::vector<double>> dataset, int dimensions);