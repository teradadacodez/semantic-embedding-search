#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "build_info.h"
#include "distance.h"
#include "plain_distance.h"

using namespace vf;

namespace {

using Clock = std::chrono::steady_clock;
using DistanceFunction = float (*)(const float*, const float*, std::size_t);

struct Contest {
    std::string name;
    DistanceFunction before;
    DistanceFunction after;
};

struct Size {
    std::size_t dim;
    std::size_t count;
};

std::vector<float> random_values(std::size_t count, std::mt19937_64& rng) {
    std::vector<float> values(count);
    for (float& x : values) x = static_cast<float>(rng() % 2001) / 1000.0f - 1.0f;
    return values;
}

double nanoseconds_per_vector(DistanceFunction function, const std::vector<float>& query,
                              const std::vector<float>& values) {
    const std::size_t dim = query.size();
    const std::size_t count = values.size() / dim;
    double total = 0.0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i) {
        total += function(query.data(), values.data() + i * dim, dim);
    }
    const double time = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    if (!std::isfinite(total)) throw std::runtime_error("a distance was not a finite number");
    return time / static_cast<double>(count);
}

double middle_value(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void run() {
    const std::size_t repeats = 31;
    const std::vector<Contest> contests{
        {"euclidean", plain_squared_euclidean, squared_euclidean},
        {"dot", plain_dot_product, dot_product},
        {"cosine", plain_cosine_similarity, cosine_similarity},
    };
    const std::vector<Size> sizes{{128, 1000}, {128, 100000}, {384, 1000}, {384, 100000}};
    std::mt19937_64 rng(42);
    std::cout << "metric,dimension,vectors,repeats,before_ns,after_ns,times_faster,"
                 "compiler,build_type,native\n";
    for (const Size& size : sizes) {
        const std::vector<float> query = random_values(size.dim, rng);
        const std::vector<float> values = random_values(size.count * size.dim, rng);
        for (const Contest& contest : contests) {
            std::vector<double> before;
            std::vector<double> after;
            for (std::size_t r = 0; r <= repeats; ++r) {
                const double old_time = nanoseconds_per_vector(contest.before, query, values);
                const double new_time = nanoseconds_per_vector(contest.after, query, values);
                if (r == 0) continue;
                before.push_back(old_time);
                after.push_back(new_time);
            }
            const double old_time = middle_value(before);
            const double new_time = middle_value(after);
            std::cout << contest.name << "," << size.dim << "," << size.count << "," << repeats << ","
                      << old_time << "," << new_time << "," << old_time / new_time << ","
                      << compiler_name() << "," << build_type() << "," << native_build() << "\n";
        }
    }
}

}

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
