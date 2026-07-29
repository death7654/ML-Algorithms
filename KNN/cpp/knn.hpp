#include "../../helpers/helper.cpp"
#include <stdlib.h>
#include <stdio.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>


struct Neighbor {
    double distance;
    double label;
};


int knn_predict(std::vector<double> input, std::vector<std::vector<double>> dataset);