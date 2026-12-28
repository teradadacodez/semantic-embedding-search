#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

#include "dataset_io.h"
#include "distance.h"
#include "flat_index.h"
#include "ivf_index.h"

namespace vf {

struct BenchmarkSettings {
    Metric metric = Metric::Euclidean;
    KMeansSettings kmeans;
    std::vector<std::size_t> ks;
    std::vector<std::size_t> nprobes;
    std::size_t warmup = 50;
    std::size_t repeats = 5;
};

struct Latency {
    double mean = 0.0;
    double p50 = 0.0;
    double p99 = 0.0;
};

struct BenchmarkRow {
    std::size_t k = 0;
    std::size_t nprobe = 0;
    double recall = 0.0;
    Latency ivf;
    Latency flat;
    double comparisons = 0.0;
};

struct BenchmarkReport {
    std::size_t dim = 0;
    std::size_t vectors = 0;
    std::size_t queries = 0;
    double build_ms = 0.0;
    std::size_t ivf_bytes = 0;
    std::size_t flat_bytes = 0;
    std::vector<BenchmarkRow> rows;
};

FloatTable queries_outside(const FloatTable& base, const FloatTable& queries);

std::vector<double> middle_times(const std::vector<std::vector<double>>& rounds);

double percentile(std::vector<double> values, double share);

double recall(const std::vector<SearchResult>& found, const std::vector<SearchResult>& correct);

std::size_t index_bytes(const FlatIndex& index);
std::size_t index_bytes(const IvfIndex& index);

BenchmarkReport run_benchmark(const FloatTable& base, const FloatTable& queries,
                              const BenchmarkSettings& settings);

void write_csv(const BenchmarkReport& report, const BenchmarkSettings& settings,
               std::ostream& out);

int run_benchmark_command(const std::vector<std::string>& arguments, std::ostream& out,
                          std::ostream& err);

}
