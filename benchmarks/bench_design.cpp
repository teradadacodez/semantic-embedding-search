#include <iostream>
#include <string>
#include <vector>

#include "design_checks.h"

int main(int argc, char** argv) {
    const std::vector<std::string> arguments(argv + (argc > 0 ? 1 : 0), argv + argc);
    return vf::run_design_command(arguments, std::cout, std::cerr);
}
