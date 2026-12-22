#pragma once

// A very small test helper. Unlike assert(), these checks also run in Release
// builds, and a failure does not hide the ones after it.

#include <cmath>
#include <iostream>

namespace check {

inline int failures = 0;

inline void report(bool ok, const char* text, const char* file, int line) {
    if (!ok) {
        ++failures;
        std::cerr << file << ":" << line << ": FAILED: " << text << "\n";
    }
}

inline int finish(const char* name) {
    if (failures == 0) {
        std::cout << name << ": all checks passed\n";
        return 0;
    }
    std::cerr << name << ": " << failures << " check(s) failed\n";
    return 1;
}

}  // namespace check

#define CHECK(condition) check::report((condition), #condition, __FILE__, __LINE__)

#define CHECK_NEAR(actual, expected, tolerance)                                            \
    check::report(std::fabs(static_cast<double>(actual) - static_cast<double>(expected)) <= \
                      (tolerance),                                                         \
                  #actual " is close to " #expected, __FILE__, __LINE__)

#define CHECK_THROWS(expression, exception_type)                                     \
    do {                                                                             \
        bool caught = false;                                                         \
        try {                                                                        \
            (void)(expression);                                                      \
        } catch (const exception_type&) {                                            \
            caught = true;                                                           \
        } catch (...) {                                                              \
        }                                                                            \
        check::report(caught, #expression " throws " #exception_type, __FILE__, __LINE__); \
    } while (false)
