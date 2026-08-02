/* ----------------------------------------------------------------------------------------------------
  - Author
    - Robinson George Arysseril

  - The goal of this is to implement the ID3 Decision tree algorithm based on entropy and information gain
  - entropy = -(positive / total)log2(positive/total) - (negative/total)log2(negative/total)
  - Information Gain(S, A) = Entropy(S) - SUM [ (|S_v| / |S|) * Entropy(S_v) ]

- ID3 (Iterative Dichotomiser 3)
  - It is a decision tree algorithm used for classification tasks
  - It builds the tree top-down using a greedy, non-backtracking approach
  - It selects the best attribute to split on using Information Gain (based on Entropy)
    - Entropy measures the impurity/disorder of the target labels
    - Information Gain = Parent Entropy - Weighted Average Child Entropy
  - How the tree grows:
    1. Compute dataset entropy for the current node
    2. Compute Information Gain for every remaining unused feature
    3. Split the node using the feature with the HIGHEST Information Gain
    4. Create a child branch for each unique value of that feature
    5. Repeat recursively for each branch using the remaining sub-dataset
  - Stopping conditions (Leaf creation):
    - Pure node: All samples in the node belong to the exact same class
    - Out of features: No remaining unused features to split on (predicts majority class)
    - Empty branch: No data rows match a specific feature value (predicts parent majority class)
  - Key Limitations:
    - Requires discrete/categorical features (struggles with raw continuous numbers)
    - Prone to overfitting (does not perform tree pruning natively)
    - Biased toward features with many distinct values (fixed by C4.5 using Gain Ratio)
--------------------------------------------------------------------------------------------------------------- */

#include "id3.hpp"

double entropy(int positive, int negative)
{
  int total = positive + negative;
  double positive_ratio = (double)positive / (double)total;
  double negative_ratio = (double)negative / (double)total;
  double positive_term = (positive_ratio > 0) ? positive_ratio * log2(positive_ratio) : 0.0;
  double negative_term = (negative_ratio > 0) ? negative_ratio * log2(negative_ratio) : 0.0;
  return -(positive_term + negative_term);
}

double information_gain(const std::vector<attribute> &attribute_entropy, double dataset_entropy)
{
  int total_attributes = attribute_entropy.size();
  double information_gain = dataset_entropy;

  int total_dataset_attributes = 0;
  for (int i = 0; i < total_attributes; i++)
  {
    total_dataset_attributes += attribute_entropy[i].positive + attribute_entropy[i].negative;
  }

  if (total_dataset_attributes == 0)
  {
    return 0.0;
  }

  for (int i = 0; i < total_attributes; i++)
  {
    information_gain -= attribute_entropy[i].entropy * ((double)(attribute_entropy[i].positive + attribute_entropy[i].negative) / total_dataset_attributes);
  }
  return information_gain;
}

Node *build_decision_tree(std::vector<std::vector<double>> dataset)
{

  int dataset_cols = dataset.size();
  int dataset_rows = dataset[0].size();
  int total_features = dataset_cols - 1;

  Node *parent = new Node();
  std::vector<double> entropies;
  attribute attributes;
  int positive = 0;
  int negative = 0;
  for (int i = 0; i < dataset_rows; i++)
  {
    if (dataset[dataset_cols - 1][i] == 1)
    {
      positive++;
    }
    else
    {
      negative++;
    }
  }

  if (total_features < 1)
  {
    parent->is_leaf = true;
    parent->prediction = (positive >= negative) ? 1 : 0;
    return parent;
  }

  double dataset_entropy = entropy(positive, negative);

  // pure dataset classes
  if (dataset_entropy == 0)
  {
    if (positive > 0)
    {
      parent->prediction = 1;
    }
    else
    {
      parent->prediction = 0;
    }
    parent->is_leaf = true;
    return parent;
  }

  std::map<int, double> attribute_information_gain;
  for (int i = 0; i < dataset_cols - 1; i++)
  {
    std::map<double, attribute> temp;
    for (int j = 0; j < dataset_rows; j++)
    {
      double value = dataset[i][j];
      double label = dataset[dataset_cols - 1][j];
      if (label == 1)
      {
        temp[value].positive++;
      }
      else
      {
        temp[value].negative++;
      }
    }
    std::vector<attribute> branch_list;
    for (const auto &pair : temp)
    {
      attribute attr = pair.second;
      attr.entropy = entropy(attr.positive, attr.negative);
      branch_list.push_back(attr);
    }
    double gain = information_gain(branch_list, dataset_entropy);
    attribute_information_gain[i] = gain;
  }

  int highest_gain_index = -1;
  double highest_gain_value = -1;

  for (const auto &pair : attribute_information_gain)
  {
    double gain = pair.second;
    if (gain > highest_gain_value)
    {
      highest_gain_value = gain;
      highest_gain_index = pair.first;
    }
  }

  if (highest_gain_index == -1 || highest_gain_value <= 0)
  {
    parent->is_leaf = true;
    parent->prediction = (positive >= negative) ? 1 : 0;
    return parent;
  }

  parent->split_attribute_index = highest_gain_index;
  std::map<double, std::vector<std::vector<double>>> sub_datasets;

  for (int row = 0; row < dataset_rows; row++)
  {
    double branch_val = dataset[highest_gain_index][row];

    int sub_col_idx = 0;
    for (int col = 0; col < dataset_cols; col++)
    {
      if (col == highest_gain_index)
      {
        continue;
      }
      if (sub_datasets[branch_val].size() <= sub_col_idx)
      {
        sub_datasets[branch_val].push_back(std::vector<double>());
      }
      sub_datasets[branch_val][sub_col_idx].push_back(dataset[col][row]);
      sub_col_idx++;
    }
  }

  for (auto &pair : sub_datasets)
  {
    double branch_val = pair.first;
    auto &sub_data = pair.second;

    parent->children[branch_val] = build_decision_tree(sub_data);
  }

  return parent;
}

int predict(const std::map<int, double> &value, Node *root)
{
  if (root == nullptr)
    return -1;

  Node *current = root;

  while (!current->is_leaf)
  {
    int feature_col = current->split_attribute_index;

    if (value.count(feature_col) == 0)
    {
      return -1;
    }

    double feature_val = value.at(feature_col);
    if (current->children.count(feature_val) == 0)
    {
      return -1;
    }
    if (current == nullptr)
    {
      return -1;
    }
    current = current->children[feature_val];
  }

  return current->prediction;
}

int main(void)
{
  std::string filename = "play_tennis.csv";
  std::vector<std::vector<double>> dataset = *read_csv(&filename);
  int rows = dataset.size();
  if (rows == 0)
  {
    printf("Unable to Load Rows, Fatal Error");
    return -1;
  }
  int dimensions = dataset[0].size();
  std::vector<std::vector<double>> transposed_dataset(dimensions, std::vector<double>(rows));

  for (int i = 0; i < rows; i++)
  {
    for (int j = 0; j < dimensions; j++)
    {
      transposed_dataset[j][i] = dataset[i][j];
    }
  }

  Node *tree = build_decision_tree(transposed_dataset);

  // Evaluate accuracy across all rows
  int correct_predictions = 0;

  for (int i = 0; i < rows; i++)
  {
    // Construct the sample map
    std::map<int, double> sample;
    for (int col = 0; col < dimensions - 1; col++)
    {
      sample[col] = dataset[i][col];
    }

    int actual_label = (int)dataset[i][dimensions - 1];
    int predicted_label = predict(sample, tree);

    if (predicted_label == actual_label)
    {
      correct_predictions++;
    }
  }

  double accuracy = ((double)correct_predictions / rows) * 100.0;
  printf("Training Accuracy: %.2f%%\n", accuracy);

  return 0;
}