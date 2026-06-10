#include "helper.hpp"


std::unique_ptr<std::vector<std::vector<double>>> read_csv(std::string *filename)
{
  if (filename == nullptr)
  {
    printf("Cannot Read Name\n");
    return nullptr;
  }
  
  auto vecPtr = std::make_unique<std::vector<std::vector<double>>>();
  const char *file = filename->c_str();
  FILE *ptr = fopen(file, "r");

  int dimensions = 1;
  long long int entities = 0;

  char ch;

  while((ch = getc(ptr)) != '\n')
  {
    if(ch == ',')
    {
      dimensions++;
    }
  }

  std::vector<double> temp;
  int col_number = 0;

  while((ch = getc(ptr)) != EOF)
  {
    std::string str_temp;
    while(ch != '\n' && ch != ',')
    {
      str_temp += ch;
      ch = getc(ptr);
    }
    double double_temp = std::stod(str_temp);
    if(col_number > 0)
    {
      temp.push_back(double_temp);
    }

    col_number += 1;

    if(ch == '\n')
    {
      vecPtr->push_back(temp);
      temp.clear();
      col_number = 0;
    }
  }

  return vecPtr;
}

double random()
{
  static u64 s0 = 123456789;
  static u64 s1 = 362436069;

  u64 x = s0;
  u64 const y = s1;

  s0 = y;
  x ^= x << 23;
  s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
  u64 raw_int = s1 + y;
  double zero_to_one = (double)raw_int / (double)UINT64_MAX;
  return (zero_to_one * 0.02) - 0.01;
}

double calculate_mse(std::vector<double> coeff, std::vector<std::vector<double>> dataset)
{
  int rows = dataset.size();
  int dimensions = dataset[0].size();
  int target = dimensions - 1;
  double mse = 0;
  double predicted_value = 0;
  double target_value = 0;
  double residual = 0;

  for(int i = 0; i < rows; i++)
  {
    target_value = dataset[i][target];
    predicted_value = 0;

    for(int j = 0; j < target; j++)
    {
      predicted_value += (coeff[j+1] * dataset[i][j]);
    }
    predicted_value += coeff[0];
    residual = target_value - predicted_value;

    mse += (residual * residual);
  }

  return mse / rows;
}






