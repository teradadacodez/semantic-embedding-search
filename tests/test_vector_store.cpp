#include "vector_store.h"

#include <limits>
#include <stdexcept>
#include <vector>

#include "check.h"

using namespace vf;

namespace {

void stores_and_returns_vectors() {
    VectorStore store(3);
    CHECK(store.empty());
    store.add(10, {1, 2, 3});
    store.add(-5, {4, 5, 6});

    CHECK(store.size() == 2);
    CHECK(store.dim() == 3);
    CHECK(store.id_at(1) == -5);
    CHECK(store.find(-5) == std::size_t{1});
    CHECK(!store.find(99).has_value());

    const float* second = store.vector_at(1);
    CHECK(second[0] == 4 && second[1] == 5 && second[2] == 6);
    // Continuous layout: vector 1 starts right after vector 0.
    CHECK(second == store.data() + 3);
}

void bulk_insert_keeps_order() {
    VectorStore store(2);
    store.add(1, {0, 0});
    store.add_batch({7, 8, 9}, {1, 2, 3, 4, 5, 6});
    CHECK(store.size() == 4);
    CHECK(store.find(8) == std::size_t{2});
    CHECK(store.vector_at(2)[0] == 3 && store.vector_at(2)[1] == 4);

    store.add_batch({}, {});
    CHECK(store.size() == 4);
}

void refuses_bad_single_inserts() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    CHECK_THROWS(VectorStore(0), std::invalid_argument);

    VectorStore store(2);
    store.add(1, {1, 1});
    CHECK_THROWS(store.add(2, {1}), std::invalid_argument);
    CHECK_THROWS(store.add(2, {1, 2, 3}), std::invalid_argument);
    CHECK_THROWS(store.add(1, {9, 9}), std::invalid_argument);
    CHECK_THROWS(store.add(2, {1, nan}), std::invalid_argument);
    CHECK_THROWS(store.add(2, {-inf, 1}), std::invalid_argument);

    CHECK(store.size() == 1);
    CHECK(store.vector_at(0)[0] == 1);
    CHECK(!store.find(2).has_value());
}

// The first vector of each batch is fine. It must not be kept when a later one
// is refused.
void bad_batch_changes_nothing() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    VectorStore store(2);
    store.add(1, {1, 1});

    const std::vector<VectorId> fresh{2, 3};
    const std::vector<VectorId> clashes_with_store{2, 1};
    const std::vector<VectorId> repeats_inside_batch{2, 2};
    const std::vector<float> good{5, 5, 6, 6};
    const std::vector<float> too_short{5, 5, 6};
    const std::vector<float> has_nan{5, 5, 6, nan};

    CHECK_THROWS(store.add_batch(clashes_with_store, good), std::invalid_argument);
    CHECK_THROWS(store.add_batch(repeats_inside_batch, good), std::invalid_argument);
    CHECK_THROWS(store.add_batch(fresh, too_short), std::invalid_argument);
    CHECK_THROWS(store.add_batch(fresh, has_nan), std::invalid_argument);

    CHECK(store.size() == 1);
    CHECK(!store.find(2).has_value());

    // The same IDs still work once the data is valid.
    store.add_batch(fresh, good);
    CHECK(store.size() == 3);
}

void refuses_bad_positions() {
    VectorStore store(2);
    CHECK_THROWS(store.vector_at(0), std::out_of_range);
    CHECK_THROWS(store.id_at(0), std::out_of_range);
}

}  // namespace

int main() {
    stores_and_returns_vectors();
    bulk_insert_keeps_order();
    refuses_bad_single_inserts();
    bad_batch_changes_nothing();
    refuses_bad_positions();
    return check::finish("test_vector_store");
}
