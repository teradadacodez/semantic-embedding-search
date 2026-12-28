#include "options.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <system_error>

namespace vf {

namespace {

std::uint64_t parse_number(const std::string& name, const std::string& given,
                           std::uint64_t lowest) {
    std::uint64_t value = 0;
    const char* end = given.data() + given.size();
    const auto [stop, error] = std::from_chars(given.data(), end, value);
    if (error != std::errc() || stop != end || value < lowest ||
        value > std::numeric_limits<std::size_t>::max()) {
        throw UsageError(name + " must be a whole number of at least " + std::to_string(lowest) +
                         ", got '" + given + "'");
    }
    return value;
}

}

Options::Options(const std::vector<std::string>& arguments,
                 const std::vector<std::string>& allowed) {
    for (std::size_t i = 1; i < arguments.size(); i += 2) {
        const std::string& name = arguments[i];
        if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
            throw UsageError("unknown option '" + name + "' for " + arguments[0]);
        }
        if (i + 1 == arguments.size() || arguments[i + 1].rfind("--", 0) == 0) {
            throw UsageError(name + " needs a value");
        }
        if (!values_.emplace(name, arguments[i + 1]).second) {
            throw UsageError(name + " is given twice");
        }
    }
}

const std::string& Options::text(const std::string& name) const {
    const auto it = values_.find(name);
    if (it == values_.end()) throw UsageError(name + " is missing");
    return it->second;
}

std::uint64_t Options::number(const std::string& name, std::uint64_t lowest) const {
    return parse_number(name, text(name), lowest);
}

std::size_t Options::count(const std::string& name) const {
    return static_cast<std::size_t>(number(name, 1));
}

std::optional<std::size_t> Options::optional_count(const std::string& name) const {
    if (!has(name)) return std::nullopt;
    return count(name);
}

std::vector<std::size_t> Options::counts(const std::string& name) const {
    const std::string& given = text(name);
    std::vector<std::size_t> values;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = given.find(',', start);
        const std::string part = given.substr(start, comma - start);
        values.push_back(static_cast<std::size_t>(parse_number(name, part, 1)));
        if (comma == std::string::npos) return values;
        start = comma + 1;
    }
}

Metric Options::metric(const std::string& name) const {
    try {
        return parse_metric(text(name));
    } catch (const std::invalid_argument& e) {
        throw UsageError(e.what());
    }
}

void Options::refuse(const std::vector<std::string>& names, const std::string& reason) const {
    for (const std::string& name : names) {
        if (has(name)) throw UsageError(name + " " + reason);
    }
}

}
