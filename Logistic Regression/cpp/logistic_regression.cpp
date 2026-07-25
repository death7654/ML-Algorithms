/* ----------------------------------------------------------------------------------------------------
  - Author
    - Robinson George Arysseril

  - The goal of this is to implement logistic regression, the funniest thing is that it works on top of
    linear regression
  - Logistic regression can be represented as  1 / (1 + e ^ (-z)), where z is simply the linear regression
    equation
  - Although we have implemented Linear Regression, I will reimplement it here to solidify machine learning
    concepts

  - For more detailed notes check out the Linear Regression folder

  - Logistic Regression
    - It is a classifier
    - it squashes the linear regression function that goes from -infinity to +infinity to a probabilstic value
      between 0 and 1
    - there are 2 types
      - Binary
      - Multiple
    - it is based on the log of odds, where odds = p / 1 - p


  - Resources used
    - Statquest logistic regression
      - https://youtube.com/playlist?list=PLblh5JKOoLUKxzEP5HA2d-Li7IJkHfXSe&si=wq11gFBeYU-fGLmO
    - geeksforgeeks
      - https://www.geeksforgeeks.org/machine-learning/understanding-logistic-regression/
--------------------------------------------------------------------------------------------------------------- */

#include "logistic_regression.hpp"

std::vector<double> linear_regression(std::vector<double> coef, std::vector<std::vector<double>> dataset)
{
  int dimensions = coef.size();
  int rows = dataset.size();

  for (int _ = 0; _ < iterations; _++)
  {
    std::vector<double> iter_weights(dimensions);

    for (int i = 0; i < rows; i++)
    {
      double total = 0;
      double error = 0;
      double target = dataset[i][dimensions - 1];

      for (int j = 0; j < dimensions-1; j++)
      {
        total = total + (dataset[i][j] * coef[j + 1]);
      }

      total += coef[0];
      double y_hat = stable_sigmoid(total);
      error = y_hat - target;

      iter_weights[0] += error;

      for (int j = 0; j < dimensions - 1; j++)
      {
        iter_weights[j + 1] = iter_weights[j + 1] + (dataset[i][j] * error);
      }
    }
    for (int i = 0; i < dimensions - 1; i++)
    {
      double learning_bias = (learning_rate * iter_weights[i]) / rows;
      coef[i] -= learning_bias;
    }
  }

  return coef;
}

double stable_sigmoid(double z)
{
  if (z >= 0)
  {
    return 1.0 / (1.0 + exp(-z));
  }
  else
  {
    double ez = exp(z);
    return ez / (1.0 + ez);
  }
}

int logistic_regression(std::vector<double> coef, std::vector<double> data)
{
  int num_features = data.size() - 1;
  double z = coef[0];

  for (int i = 0; i < num_features; i++)
  {
    z += coef[i + 1] * data[i];
  }
  double probability = stable_sigmoid(z);

  if (probability > 0.50)
  {
    return 1;
  }
  return 0;
}

int main(void)
{
  std::string filename = "breast_cancer.csv";
  std::vector<std::vector<double>> dataset = *read_csv(&filename);
  z_score(dataset);

  int rows = dataset.size();

  if (rows == 0)
  {
    printf("Invalid dataset");
    return -1;
  }

  int dimensions = dataset[0].size();
  printf("File Name: %s\nRows: %d\nDimensions:%d\n", filename.c_str(), rows, dimensions);
  std::vector<double> coeff(dimensions);

  for (int i = 0; i < dimensions; i++)
  {
    coeff[i] = random();
  }
  coeff[0] = 1;
  coeff = linear_regression(coeff, dataset);

  int predicted_correct = 0;
  int current_prediction = 0;

  for (int i = 0; i < rows; i++)
  {
    current_prediction = logistic_regression(coeff, dataset[i]);
    if (current_prediction == dataset[i][dimensions - 1])
    {
      predicted_correct += 1;
    }
  }

  double accuracy = (double)predicted_correct / rows;

  printf("Accuracy: %f", accuracy);
  return 0;
}