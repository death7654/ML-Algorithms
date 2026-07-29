#include "knn.hpp"

void max_heapify(std::vector<Neighbor> &heap, int heap_size, int i)
{
  int largest = i;
  int left = 2 * i + 1;
  int right = 2 * i + 2;

  if (left < heap_size && heap[left].distance > heap[largest].distance)
  {
    largest = left;
  }

  if (right < heap_size && heap[right].distance > heap[largest].distance)
  {
    largest = right;
  }

  if (largest != i)
  {
    std::swap(heap[i], heap[largest]);
    max_heapify(heap, heap_size, largest);
  }
}

void heap_sort(std::vector<Neighbor> &arr)
{
  int n = arr.size();

  for (int i = n / 2 - 1; i >= 0; i--)
  {
    max_heapify(arr, n, i);
  }

  for (int i = n - 1; i > 0; i--)
  {
    std::swap(arr[0], arr[i]);
    max_heapify(arr, i, 0);
  }
}

int knn_predict(const std::vector<double> &input,
                const std::vector<std::vector<double>> &dataset,
                int k)
{
  int rows = dataset.size();
  int dimensions = dataset[0].size();
  int feature_dims = dimensions - 1;
  int label_col = dimensions - 1;

  std::vector<Neighbor> k_neighbors;

  for (int row = 0; row < rows; row++)
  {
    double totals = 0.0;
    for (int col = 0; col < feature_dims; col++)
    {
      double diff = input[col] - dataset[row][col];
      totals += (diff * diff);
    }
    double dist = std::sqrt(totals);
    double label = dataset[row][label_col];

    if ((int)k_neighbors.size() < k)
    {
      k_neighbors.push_back({dist, label});
      if ((int)k_neighbors.size() == k)
      {
        for (int h = k / 2 - 1; h >= 0; h--)
        {
          max_heapify(k_neighbors, k, h);
        }
      }
    }
    else if (dist < k_neighbors[0].distance)
    {
      k_neighbors[0] = {dist, label};
      max_heapify(k_neighbors, k, 0);
    }
  }

  heap_sort(k_neighbors);

  int class_a = 0;
  int class_b = 0;
  for (int i = 0; i < k_neighbors.size(); i++)
  {
    if (k_neighbors[i].label == 0)
    {
      class_a += 1;
    }
    else
    {
      class_b += 1;
    }
  }

  if (class_a > class_b)
  {
    return 0;
  }
  return 1;
}

int main(void)
{
  std::string filename = "iris.csv";
  std::vector<std::vector<double>> dataset = *read_csv(&filename);

  int rows = dataset.size();
  if (rows == 0)
  {
    printf("Unable to Load Rows, Fatal Error");
    return -1;
  }
  int dimensions = dataset[0].size();

  printf("File Name: %s\nRows: %d\nDimensions:%d\n", filename.c_str(), rows, dimensions);
  std::vector<double> sample_input = {5.1, 3.5, 1.4, 0.2};
  int k = 3;

  double predicted_class = knn_predict(sample_input, dataset, k);

  printf("Predicted Class %f", predicted_class);

  return 0;
}