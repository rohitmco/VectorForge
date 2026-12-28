#include "vectorforge/vectorforge.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <unordered_set>

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            throw std::runtime_error("CHECK failed: " #condition);          \
        }                                                                    \
    } while (false)

namespace {

double recall_at_k(const std::vector<vf::SearchResult>& exact,
                   const std::vector<vf::SearchResult>& approximate) {
    std::unordered_set<vf::VectorId> ids;
    for (const auto& result : exact) ids.insert(result.id);
    std::size_t matches = 0;
    for (const auto& result : approximate) matches += ids.contains(result.id) ? 1 : 0;
    return exact.empty() ? 1.0 : static_cast<double>(matches) / exact.size();
}

void check_same_results(const std::vector<vf::SearchResult>& first,
                        const std::vector<vf::SearchResult>& second) {
    CHECK(first.size() == second.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        CHECK(first[i].id == second[i].id);
        CHECK(std::abs(first[i].score - second[i].score) < 1e-5f);
    }
}

} // namespace

int main() {
    try {
        // Metric calculations and validation.
        CHECK(std::abs(vf::dot_product({1, 2}, {3, 4}) - 11.0f) < 1e-5f);
        CHECK(std::abs(vf::euclidean_distance({0, 0}, {3, 4}) - 5.0f) < 1e-5f);
        CHECK(std::abs(vf::cosine_similarity({1, 0}, {0, 1})) < 1e-5f);
        CHECK(vf::cosine_similarity({0, 0}, {1, 0}) == 0.0f);

        bool threw = false;
        try { (void)vf::dot_product({1}, {1, 2}); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);

        vf::VectorStorage database(3);
        database.bulk_insert({
            {10, {1, 0, 0}}, {11, {0.9f, 0.1f, 0}},
            {12, {0, 1, 0}}, {13, {0, 0, 1}}, {14, {-1, 0, 0}},
        });
        CHECK(database.size() == 5);
        CHECK(vf::brute_force_search(database, {1, 0, 0}, 3)[0].id == 10);
        CHECK(vf::brute_force_search(database, {1, 0, 0}, 0).empty());

        vf::IVFIndex ivf(3, 2, 15);
        ivf.build(database);
        const auto ivf_before = ivf.search(database, {1, 0, 0}, 3, 2, vf::Metric::Cosine);
        CHECK(ivf_before.size() == 3);
        CHECK(ivf.memory_bytes() > 0);

        vf::HNSWIndex hnsw(3, 3, 12, 17);
        hnsw.build(database);
        const auto hnsw_before = hnsw.search(database, {1, 0, 0}, 2, 8);
        CHECK(hnsw_before.size() == 2);
        CHECK(hnsw_before[0].id == 10);
        CHECK(hnsw.max_level() >= 0);
        CHECK(hnsw.memory_bytes() > 0);

        vf::LSHIndex lsh(3, 8, 8);
        lsh.build(database);
        const auto lsh_before = lsh.search(database, {1, 0, 0}, 5);
        CHECK(lsh_before.size() <= 5);
        CHECK(lsh.memory_bytes() > 0);

        // Storage and every ANN index can be saved and loaded.
        const auto folder = std::filesystem::temp_directory_path();
        const auto storage_file = folder / "vectorforge_test.vf";
        const auto ivf_file = folder / "vectorforge_test.ivf";
        const auto hnsw_file = folder / "vectorforge_test.hnsw";
        const auto lsh_file = folder / "vectorforge_test.lsh";
        vf::save_storage(database, storage_file);
        const auto loaded = vf::load_storage(storage_file);
        CHECK(loaded.size() == 5 && loaded.dimension() == 3);
        CHECK(loaded.get(10).has_value());

        ivf.save(ivf_file);
        vf::IVFIndex loaded_ivf(3, 2, 15);
        loaded_ivf.load(ivf_file);
        check_same_results(ivf_before,
            loaded_ivf.search(loaded, {1, 0, 0}, 3, 2, vf::Metric::Cosine));

        vf::HNSWIndex loaded_hnsw(3, 3, 12, 17);
        hnsw.save(hnsw_file);
        loaded_hnsw.load(hnsw_file);
        check_same_results(hnsw_before, loaded_hnsw.search(loaded, {1, 0, 0}, 2, 8));

        vf::LSHIndex loaded_lsh(3, 8, 8);
        lsh.save(lsh_file);
        loaded_lsh.load(lsh_file);
        check_same_results(lsh_before, loaded_lsh.search(loaded, {1, 0, 0}, 5));

        // Deterministic larger sample: graph should recover a useful fraction
        // of exact neighbours when its search breadth is increased.
        vf::VectorStorage larger(8);
        std::vector<vf::VectorRecord> batch;
        for (std::size_t i = 0; i < 240; ++i) {
            std::vector<float> values(8, 0.0f);
            values[i % 8] = 1.0f;
            values[(i + 1) % 8] = static_cast<float>(i % 11) / 20.0f;
            batch.push_back({i + 1000, std::move(values)});
        }
        larger.bulk_insert(std::move(batch));
        vf::HNSWIndex larger_hnsw(8, 8, 48, 9);
        larger_hnsw.build(larger);
        const std::vector<float> query{1, 0.1f, 0, 0, 0, 0, 0, 0};
        const auto exact = vf::brute_force_search(larger, query, 10);
        const auto approximate = larger_hnsw.search(larger, query, 10, 100);
        CHECK(recall_at_k(exact, approximate) >= 0.5);

        // Invalid batch insertion must not partially modify storage.
        threw = false;
        try { database.bulk_insert({{20, {1, 2, 3}}, {21, {1, 2}}}); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw && database.size() == 5);
        threw = false;
        try { database.insert(10, {1, 2, 3}); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
        CHECK(database.erase(14));
        CHECK(!database.get(14).has_value());

        std::filesystem::remove(storage_file);
        std::filesystem::remove(ivf_file);
        std::filesystem::remove(hnsw_file);
        std::filesystem::remove(lsh_file);
        std::cout << "All VectorForge tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
