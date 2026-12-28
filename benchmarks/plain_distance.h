#pragma once

#include <cstddef>

namespace vf {

float plain_squared_euclidean(const float* a, const float* b, std::size_t dim);

float plain_dot_product(const float* a, const float* b, std::size_t dim);

float plain_cosine_similarity(const float* a, const float* b, std::size_t dim);

}
