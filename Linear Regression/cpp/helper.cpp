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