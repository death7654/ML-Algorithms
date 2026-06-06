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

  - https://www.geeksforgeeks.org/machine-learning/ml-linear-regression/

   ----------------------------------------- */

#include "./regression.hpp"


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

  for(int i = 0; i < dimensions; i++)
  {
    printf("%f\t", dataset[0][i]);
  }
  printf("\n");
}