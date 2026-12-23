#include "dataset_io.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

namespace vf {

namespace {

constexpr std::size_t field_bytes = 4;

static_assert(sizeof(float) == field_bytes && std::numeric_limits<float>::is_iec559,
              "VectorForge needs 32-bit IEEE floats");

template <typename Value>
Value decode(const unsigned char* bytes) {
    const std::uint32_t bits = static_cast<std::uint32_t>(bytes[0]) |
                               static_cast<std::uint32_t>(bytes[1]) << 8 |
                               static_cast<std::uint32_t>(bytes[2]) << 16 |
                               static_cast<std::uint32_t>(bytes[3]) << 24;
    Value value;
    std::memcpy(&value, &bits, field_bytes);
    return value;
}

template <typename Value>
void encode(Value value, unsigned char* bytes) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, field_bytes);
    for (std::size_t i = 0; i < field_bytes; ++i) {
        bytes[i] = static_cast<unsigned char>(bits >> (8 * i) & 0xFFu);
    }
}

template <typename Value>
VectorTable<Value> read_table(const std::filesystem::path& path,
                              std::optional<std::size_t> limit) {
    const std::string name = "'" + path.string() + "'";
    if (limit && *limit == 0) {
        throw std::invalid_argument("the limit on vectors read must be at least 1");
    }

    std::error_code error;
    const std::uintmax_t file_bytes = std::filesystem::file_size(path, error);
    std::ifstream file(path, std::ios::binary);
    if (error || !file) {
        throw std::runtime_error("cannot open " + name);
    }
    if (file_bytes == 0) {
        throw std::runtime_error(name + " is empty");
    }

    VectorTable<Value> table;
    std::vector<unsigned char> buffer(field_bytes);
    std::uintmax_t bytes_left = file_bytes;
    for (std::size_t row = 0; bytes_left > 0 && (!limit || row < *limit); ++row) {
        const std::string where = name + ", vector " + std::to_string(row);
        if (bytes_left < field_bytes) {
            throw std::runtime_error(where + ": the file is cut off");
        }
        if (!file.read(reinterpret_cast<char*>(buffer.data()), field_bytes)) {
            throw std::runtime_error(where + ": reading failed");
        }
        bytes_left -= field_bytes;

        const std::int32_t dim = decode<std::int32_t>(buffer.data());
        if (dim < 1) {
            throw std::runtime_error(where + ": dimension " + std::to_string(dim) +
                                     " is not valid");
        }
        if (row > 0 && static_cast<std::size_t>(dim) != table.dim) {
            throw std::runtime_error(where + ": dimension " + std::to_string(dim) +
                                     " differs from the first vector's " +
                                     std::to_string(table.dim));
        }
        const std::uintmax_t row_bytes = static_cast<std::uintmax_t>(dim) * field_bytes;
        if (bytes_left < row_bytes) {
            throw std::runtime_error(where + ": the file is cut off (needs " +
                                     std::to_string(row_bytes) + " more bytes, has " +
                                     std::to_string(bytes_left) + ")");
        }

        if (row == 0) {
            table.dim = static_cast<std::size_t>(dim);
            buffer.resize(static_cast<std::size_t>(row_bytes));
            std::uintmax_t rows = file_bytes / (field_bytes + row_bytes);
            if (limit) rows = std::min<std::uintmax_t>(rows, *limit);
            table.values.reserve(static_cast<std::size_t>(rows) * table.dim);
        }
        if (!file.read(reinterpret_cast<char*>(buffer.data()),
                       static_cast<std::streamsize>(row_bytes))) {
            throw std::runtime_error(where + ": reading failed");
        }
        bytes_left -= row_bytes;
        for (std::size_t i = 0; i < table.dim; ++i) {
            table.values.push_back(decode<Value>(buffer.data() + i * field_bytes));
        }
    }
    return table;
}

template <typename Value>
void write_table(const std::filesystem::path& path, const VectorTable<Value>& table) {
    if (table.dim == 0 ||
        table.dim > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("cannot write vectors of dimension " +
                                    std::to_string(table.dim));
    }
    if (table.values.empty() || table.values.size() % table.dim != 0) {
        throw std::invalid_argument(std::to_string(table.values.size()) +
                                    " values do not form whole vectors of dimension " +
                                    std::to_string(table.dim));
    }

    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        throw std::runtime_error("cannot create '" + path.string() + "'");
    }
    std::vector<unsigned char> buffer((table.dim + 1) * field_bytes);
    encode(static_cast<std::int32_t>(table.dim), buffer.data());
    for (std::size_t row = 0; row < table.count(); ++row) {
        for (std::size_t i = 0; i < table.dim; ++i) {
            encode(table.values[row * table.dim + i], buffer.data() + (i + 1) * field_bytes);
        }
        file.write(reinterpret_cast<const char*>(buffer.data()),
                   static_cast<std::streamsize>(buffer.size()));
    }
    file.close();
    if (!file) {
        throw std::runtime_error("writing '" + path.string() + "' failed");
    }
}

}

FloatTable read_fvecs(const std::filesystem::path& path, std::optional<std::size_t> limit) {
    return read_table<float>(path, limit);
}

IntTable read_ivecs(const std::filesystem::path& path, std::optional<std::size_t> limit) {
    return read_table<std::int32_t>(path, limit);
}

void write_fvecs(const std::filesystem::path& path, const FloatTable& table) {
    write_table(path, table);
}

void write_ivecs(const std::filesystem::path& path, const IntTable& table) {
    write_table(path, table);
}

}
