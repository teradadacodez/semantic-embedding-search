#pragma once

#include <cstddef>
#include <string>

namespace vf {

enum class Metric {
    Euclidean,
    DotProduct,
    Cosine,
};

float squared_euclidean(const float* a, const float* b, std::size_t dim);

float dot_product(const float* a, const float* b, std::size_t dim);

float cosine_similarity(const float* a, const float* b, std::size_t dim);

void scale_to_unit_length(float* vector, std::size_t dim);

float search_distance(Metric metric, const float* a, const float* b, std::size_t dim);

float display_value(Metric metric, float distance);

std::string metric_name(Metric metric);
Metric parse_metric(const std::string& name);

}
