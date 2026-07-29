/* ---------------------------------------------------------------------------
- Authors
  - Robinson George Arysseril

- This is a raw implementation of the KNN Machine learnign Algorithm

- Theory
  - This is a lazy machine learning algorithm meaning that it only "learns"
    when you are actively using it to predict a value
  - it uses the eucledian distance formula 
    - sqrt((x2 - x1) ^ 2 - (y2 - y1) ^ 2 ... (n2 - n1) ^ 2)
  
  - let k be the total number of closest points that are used to calculate
    the class
  - example
    10 0
    11 1
    12 0
  - then the predicted class is 0
---------------------------------------------------------------------------*/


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