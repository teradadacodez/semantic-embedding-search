#include <iostream>
#include <string>
#include <vector>

#include "benchmark.h"

int main(int argc, char** argv) {
    const std::vector<std::string> arguments(argv + (argc > 0 ? 1 : 0), argv + argc);
    return vf::run_benchmark_command(arguments, std::cout, std::cerr);
}
