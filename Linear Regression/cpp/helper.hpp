#include <stdio.h>
#include <vector>
#include <memory>
#include <string>

std::unique_ptr<std::vector<std::vector<double>>> read_csv(std::string *filename);
