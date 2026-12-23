#include "dataset_io.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"

using namespace vf;

namespace {

const std::filesystem::path path = "test_dataset_io.tmp";

void write_bytes(const std::string& bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string file_bytes() {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::string error_from_reading() {
    try {
        read_fvecs(path);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

bool mentions(const std::string& text, const std::string& words) {
    return text.find(words) != std::string::npos;
}

const std::string dim_two("\x02\x00\x00\x00", 4);
const std::string dim_three("\x03\x00\x00\x00", 4);
const std::string one("\x00\x00\x80\x3F", 4);
const std::string minus_two("\x00\x00\x00\xC0", 4);

void reads_known_bytes() {
    write_bytes(dim_two + one + minus_two + dim_two + minus_two + one);
    const FloatTable table = read_fvecs(path);
    CHECK(table.dim == 2);
    CHECK(table.count() == 2);
    CHECK((table.values == std::vector<float>{1, -2, -2, 1}));

    write_bytes(dim_two + std::string("\x0A\x0D\x1A\x00\xFF\xFF\xFF\xFF", 8));
    CHECK((read_ivecs(path).values == std::vector<std::int32_t>{0x1A0D0A, -1}));
}

void writes_known_bytes() {
    write_fvecs(path, {2, {1, -2}});
    CHECK(file_bytes() == dim_two + one + minus_two);
}

void round_trips() {
    const FloatTable floats{3, {0.1f, -0.0f, 1e-40f, 3.4e38f, 10.0f, -7.25f}};
    write_fvecs(path, floats);
    const FloatTable floats_back = read_fvecs(path);
    CHECK(floats_back.dim == 3);
    CHECK(floats_back.values == floats.values);

    const std::int32_t lowest = std::numeric_limits<std::int32_t>::min();
    const std::int32_t highest = std::numeric_limits<std::int32_t>::max();
    const IntTable ints{1, {0, 26, lowest, highest}};
    write_ivecs(path, ints);
    const IntTable ints_back = read_ivecs(path);
    CHECK(ints_back.dim == 1);
    CHECK(ints_back.values == ints.values);
}

void limit_stops_early() {
    write_fvecs(path, {2, {1, 2, 3, 4, 5, 6}});
    CHECK((read_fvecs(path, 2).values == std::vector<float>{1, 2, 3, 4}));
    CHECK(read_fvecs(path, 3).count() == 3);
    CHECK(read_fvecs(path, 100).count() == 3);
    CHECK_THROWS(read_fvecs(path, 0), std::invalid_argument);
}

void every_cut_is_refused() {
    write_fvecs(path, {2, {1, 2, 3, 4}});
    const std::string whole = file_bytes();
    CHECK(whole.size() == 24);
    for (std::size_t length = 1; length < whole.size(); ++length) {
        write_bytes(whole.substr(0, length));
        if (length == 12) {
            CHECK(read_fvecs(path).count() == 1);
        } else {
            CHECK(mentions(error_from_reading(), "cut off"));
        }
    }
}

void bad_files_are_refused() {
    write_bytes(dim_two + one + one + dim_three + one + one + one);
    CHECK(mentions(error_from_reading(), "differs"));
    CHECK(read_fvecs(path, 1).count() == 1);

    write_bytes(std::string(4, '\0'));
    CHECK(mentions(error_from_reading(), "not valid"));
    write_bytes(std::string("\xFF\xFF\xFF\xFF", 4));
    CHECK(mentions(error_from_reading(), "not valid"));
    write_bytes(std::string("\xFF\xFF\xFF\x7F", 4) + one);
    CHECK(mentions(error_from_reading(), "cut off"));
    write_bytes("");
    CHECK(mentions(error_from_reading(), "empty"));

    std::filesystem::remove(path);
    CHECK(mentions(error_from_reading(), "cannot open"));
}

void bad_tables_are_not_written() {
    CHECK_THROWS(write_fvecs(path, {0, {1}}), std::invalid_argument);
    CHECK_THROWS(write_fvecs(path, {2, {1, 2, 3}}), std::invalid_argument);
    CHECK_THROWS(write_fvecs(path, {2, {}}), std::invalid_argument);
    CHECK_THROWS(write_fvecs("no_such_folder/file.fvecs", {1, {1}}), std::runtime_error);
    CHECK(!std::filesystem::exists(path));
}

}

int main() {
    reads_known_bytes();
    writes_known_bytes();
    round_trips();
    limit_stops_early();
    every_cut_is_refused();
    bad_files_are_refused();
    bad_tables_are_not_written();
    std::filesystem::remove(path);
    return check::finish("test_dataset_io");
}
