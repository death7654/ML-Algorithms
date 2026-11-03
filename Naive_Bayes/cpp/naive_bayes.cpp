#include "naive_bayes.hpp"

int bayes(std::vector<std::vector<double>> dataset, std::vector<double> input, int num_classes)
{
  int rows = dataset.size();
  int dimensions = dataset[0].size();

  int class_col = dimensions - 1;
  int predict_dimensions = class_col;

  std::vector<double> classes(num_classes);
  // count number of elements per class
  for (int i = 0; i < rows; i++)
  {
    classes[dataset[i][class_col]] += 1;
  }

  // calculate total values;
  std::vector<double> probablities(num_classes, 1.0);
  for (int i = 0; i < predict_dimensions; i++)
  {
    double to_find_val = input[i];
    std::vector<double> counts(num_classes);
    for (int row = 0; row < rows; row++)
    {
      int index = dataset[row][class_col];
      if (dataset[row][i] == to_find_val)
      {
        counts[index] += 1;
      }
    }
    for (int j = 0; j < num_classes; j++)
    {
      probablities[j] = probablities[j] * (counts[j] / classes[j]);
    }
  }

  for (int i = 0; i < num_classes; i++)
  {
    probablities[i] = probablities[i] * (classes[i] / rows);
  }

  int highest_index = 0;
  for (int i = 1; i < num_classes; i++)
  {
    if (probablities[i] > probablities[highest_index])
    {
      highest_index = i;
    }
  }
  return highest_index;
}



int main(void)
{
  std::string filename = "iris.csv";
  std::vector<std::vector<double>> dataset = *read_csv(&filename);

  int rows = dataset.size();

  if (rows == 0)
  {
    printf("Invalid dataset");
    return -1;
  }

  int dimensions = dataset[0].size();
  printf("File Name: %s\nRows: %d\nDimensions: %d\n", filename.c_str(), rows, dimensions);

  std::vector<double> input = {6.3,2,1.0,1.5};
  int predicted = bayes(dataset, input, 3);

  printf("Predicted Class %d", predicted);

  return 0;
}