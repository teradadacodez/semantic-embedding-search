#pragma once

#include <iosfwd>
#include <string>
#include <vector>

namespace vf {

int run_command(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err);

}
