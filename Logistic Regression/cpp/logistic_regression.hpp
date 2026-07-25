#include "../../helpers/helper.cpp"

std::vector<double> linear_regression(std::vector<double> coef, std::vector<std::vector<double>> dataset);
double stable_sigmoid(double z);
int logistic_regression(std::vector<double>coef, std::vector<double> data);

const int iterations = 10000;
const double learning_rate = 0.25;
const double e = 2.71828;



