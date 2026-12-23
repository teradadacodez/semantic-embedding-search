#include "topk.h"

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.h"

using namespace vf;

namespace {

bool same(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const SearchResult& x, const SearchResult& y) {
                          return x.id == y.id && x.distance == y.distance;
                      });
}

void keeps_the_closest_in_order() {
    TopK top(3);
    top.offer(1, 9.0f);
    top.offer(2, 4.0f);
    top.offer(3, 7.0f);
    top.offer(4, 1.0f);
    top.offer(5, 8.0f);
    CHECK(top.size() == 3);
    CHECK(same(top.take_sorted(), {{4, 1.0f}, {2, 4.0f}, {3, 7.0f}}));
    CHECK(top.size() == 0);
}

void returns_fewer_when_offered_fewer() {
    TopK top(10);
    CHECK(top.take_sorted().empty());
    top.offer(8, 2.0f);
    top.offer(9, -3.0f);
    CHECK(same(top.take_sorted(), {{9, -3.0f}, {8, 2.0f}}));
}

void smaller_id_wins_ties_in_any_order() {
    std::vector<VectorId> ids{-4, 1, 2, 3, 50};
    do {
        TopK top(3);
        for (VectorId id : ids) top.offer(id, 5.0f);
        CHECK(same(top.take_sorted(), {{-4, 5.0f}, {1, 5.0f}, {2, 5.0f}}));
    } while (std::next_permutation(ids.begin(), ids.end()));
}

void matches_a_full_sort() {
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> distance(-20, 20);
    std::vector<SearchResult> all;
    for (int id = 0; id < 300; ++id) {
        all.push_back({id, static_cast<float>(distance(rng))});
    }
    for (std::size_t k = 1; k <= 310; ++k) {
        std::shuffle(all.begin(), all.end(), rng);
        TopK top(k);
        for (const SearchResult& r : all) top.offer(r.id, r.distance);

        std::vector<SearchResult> expected = all;
        std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
            return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
        });
        if (expected.size() > k) expected.resize(k);
        CHECK(same(top.take_sorted(), expected));
    }
}

void refuses_bad_input() {
    CHECK_THROWS(TopK(0), std::invalid_argument);
    TopK top(2);
    CHECK_THROWS(top.offer(1, std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
    CHECK(top.size() == 0);
}

void huge_k_does_not_reserve_memory() {
    TopK top(std::numeric_limits<std::size_t>::max());
    top.offer(1, 1.0f);
    CHECK(top.size() == 1);
}

}

int main() {
    keeps_the_closest_in_order();
    returns_fewer_when_offered_fewer();
    smaller_id_wins_ties_in_any_order();
    matches_a_full_sort();
    refuses_bad_input();
    huge_k_does_not_reserve_memory();
    return check::finish("test_topk");
}
