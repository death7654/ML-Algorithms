#include "../../helpers/helper.cpp"
#include <cmath>
#include <map>
#include <stdlib.h>

struct attribute
{
  double entropy = 0.0;
  int positive = 0;
  int negative = 0;
};

struct Node {
    bool is_leaf = false;
    
    // leaf_node
    int prediction = -1;

    // internal nodes
    int split_attribute_index = -1; // Which feature/attribute we test at this node

    // Maps an attribute value ( 0="Sunny", 1="Overcast", 2="Rain") to the child node corresponding to that branch.
    std::map<int, Node*> children; 
};


double entropy(int positive, int negative);
double information_gain(std::vector<double> attribute_entropy, double dataset_entropy);
Node *build_decision_tree(std::vector<std::vector<double>> dataset);
int predict(std::map<int, int> value, Node *root);
