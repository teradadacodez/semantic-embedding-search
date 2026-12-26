#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace vf {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "VectorForge needs 32-bit IEEE floats");

template <typename Value>
using BitsOf = std::conditional_t<sizeof(Value) == 8, std::uint64_t, std::uint32_t>;

template <typename Value>
void encode(Value value, unsigned char* bytes) {
    static_assert(sizeof(Value) == 4 || sizeof(Value) == 8, "only 4 and 8 byte values are stored");
    BitsOf<Value> bits;
    std::memcpy(&bits, &value, sizeof(Value));
    for (std::size_t i = 0; i < sizeof(Value); ++i) {
        bytes[i] = static_cast<unsigned char>(bits >> (8 * i) & 0xFFu);
    }
}

template <typename Value>
Value decode(const unsigned char* bytes) {
    static_assert(sizeof(Value) == 4 || sizeof(Value) == 8, "only 4 and 8 byte values are stored");
    BitsOf<Value> bits = 0;
    for (std::size_t i = 0; i < sizeof(Value); ++i) {
        bits |= static_cast<BitsOf<Value>>(bytes[i]) << (8 * i);
    }
    Value value;
    std::memcpy(&value, &bits, sizeof(Value));
    return value;
}

}
