#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "distance.h"

namespace vf {

class UsageError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Options {
public:
    Options(const std::vector<std::string>& arguments, const std::vector<std::string>& allowed);

    bool has(const std::string& name) const { return values_.count(name) != 0; }

    const std::string& text(const std::string& name) const;
    std::uint64_t number(const std::string& name, std::uint64_t lowest) const;
    std::size_t count(const std::string& name) const;
    std::optional<std::size_t> optional_count(const std::string& name) const;
    std::vector<std::size_t> counts(const std::string& name) const;
    Metric metric(const std::string& name) const;

    void refuse(const std::vector<std::string>& names, const std::string& reason) const;

private:
    std::map<std::string, std::string> values_;
};

}
