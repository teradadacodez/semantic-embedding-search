#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace vf {

template <typename Value>
struct VectorTable {
    std::size_t dim = 0;
    std::vector<Value> values;

    std::size_t count() const { return dim == 0 ? 0 : values.size() / dim; }
};

using FloatTable = VectorTable<float>;
using IntTable = VectorTable<std::int32_t>;

FloatTable read_fvecs(const std::filesystem::path& path,
                      std::optional<std::size_t> limit = std::nullopt);
IntTable read_ivecs(const std::filesystem::path& path,
                    std::optional<std::size_t> limit = std::nullopt);

void write_fvecs(const std::filesystem::path& path, const FloatTable& table);
void write_ivecs(const std::filesystem::path& path, const IntTable& table);

}
