#pragma once

#include <string>

namespace vf {

inline std::string compiler_name() {
#if defined(__clang__)
    return "Clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#else
    return "unknown";
#endif
}

inline std::string build_type() { return VF_BUILD_TYPE; }

inline std::string native_build() { return VF_NATIVE_BUILD; }

}
