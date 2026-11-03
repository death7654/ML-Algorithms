#include <stdio.h>
#include <vector>
#include <memory>
#include <string>
#include <stdint.h>

#define u64 uint64_t


/*
  This is for simple CSV file reading and has the following assumptions
  - there are rows that start with column numbers
  - every column has a label, like age, height, weight
  - it reads the number of dimensions in the following format,
    and counts the number of commas

    ,age,sex,bmi,bp,s1,s2,s3,s4,s5,s6,target
  
  - for the rows following the first row, it will skip the first number
    as it assumes that it is a row number
*/
std::unique_ptr<std::vector<std::vector<double>>> read_csv(std::string *filename);

/*
  - This uses the xorshift algorithm to generate random numbers

  - A good random number generator has the following attributes
    - every number has the same chance of being chosen
    - it doesnt fall into truely random hyperplanes, meaning
      they fall into the general same relative number of planes
    - the algorithm has a small period length, meaning that the
      numbers will start repeating after a small change, we don't
      want that

*/
double random();
double calculate_mse(std::vector<double> coeff, std::vector<std::vector<double>> dataset);


void z_score(std::vector<std::vector<double>>& data);

std::vector<std::vector<double>> one_shot_encoder(std::vector<std::vector<double>> dataset);

