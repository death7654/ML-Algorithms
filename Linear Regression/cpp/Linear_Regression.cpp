/* -----------------------------------------
  Author
    - Robinson George Arysseril (Death7654)

  About
    - This is an attempt by me to learn every machine
      learning algorithm from scratch. 
    - This is a raw implementation of Linear Regression 
      for both batch and stochastic
    - The accuracies will be compared with scikit learn
      on python so we can get a rough understanding on
      how well our algorithm is working as well as the 
      amount of time needed

  Background
    - Linear Regression is a supervised learning algorithm.
    - Its goal is to find a best fitting line that is able
      to predict data based on data points, think line of 
      best fit
    - if we have n dimensions we will have n + 1 variables
      or elements
    - We want to fit a line to y = theta0 + theta1x1 + theta2x2 + ...
    - Linear regression uses least squares to minimize error, and 
      those differences are called residuals

  Assumptions
    - Linear relationship between all inputs and outputs
    - Theta0 is starts at 1,  it is a dummy feature
    - there are no outliers, outliers will affect performance
    
  Resources Used

  - https://www.geeksforgeeks.org/machine-learning/ml-linear-regression/m
   ----------------------------------------- */

#include "./Linear_Regression.hpp"


std::vector<double> batch_gradient_decenst(std::vector<double> coef, std::vector<std::vector<double>> dataset)
{
  // get the dimensions of the dataset
  int rows = dataset.size(); 
  int dimensions = coef.size();

  // training loop
  for(int _ = 0; _ < iterations; _++)
  {

    // initialize weights per iteration to 0
    std::vector<double> iter_weights(dimensions); 

    // since this is batch, we process all rows per iteration
    for(int i = 0; i < rows; i++)
    {
      // initialize variables that are needed, plus target which is our goal value
      double total = 0;
      double error = 0;
      double target = dataset[i][dimensions - 1];

      // calculate the error differences and accumulate them, while ignoring theta0
      for(int j = 0; j < dimensions - 1; j++)
      {
        total = total + coef[j+1]*dataset[i][j];
      }

      // add the constant or theta 0 to the total
      total += coef[0];

      // calculate error margin
      error = target - total;

      // add error weights to theta0 of iteration weights
      iter_weights[0] += error;

      // optimize iteration weights for the next row
      for(int j = 0; j < dimensions - 1; j++)
      {
        iter_weights[j+1] = iter_weights[j+1] + (dataset[i][j] * error);
      }
    }

    // apply the iteration weights to the actaul weights
    for(int i = 0; i < dimensions; i++)
    {
      double learning_bias = (learning_rate * iter_weights[i]) / rows;
      coef[i] += learning_bias;
    }
  }

  return coef;
}


int main(void)
{
  std::string filename = "diabetes.csv";
  std::vector<std::vector<double>> dataset = *read_csv(&filename);

  int rows = dataset.size();
  if(rows == 0)
  {
    printf("Unable to Load Rows, Fatal Error");
    return -1;
  }
  int dimensions = dataset[0].size();
  printf("File Name: %s\nRows: %d\nDimensions:%d\n", filename.c_str(), rows, dimensions);

  std::vector<double> coeff(dimensions);
  for(int i = 0; i < dimensions; i++)
  {
    coeff[i] = random();
  }

  coeff = batch_gradient_decenst(coeff, dataset);

  printf("Linear Regression Equation using Batch Gradient Decent\n\n");
  printf("%f + ", coeff[0]);
  int i = 1;
  for(i = 1; i < coeff.size() - 1; i++)
  {
    printf("%fx^%d + ", coeff[i], i);
  }
  printf("%fx^%d\n", coeff[dimensions - 1], i);

  double mse = calculate_mse(coeff, dataset);
  printf("MSE: %f", mse);
}