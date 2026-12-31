#include "vectorforge/vectorforge.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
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

        // Public metric functions must reject NaN and Inf inputs.
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (const float bad : {qnan, std::numeric_limits<float>::infinity()}) {
            threw = false;
            try { (void)vf::dot_product({bad, 0.0f}, {1.0f, 0.0f}); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);

            threw = false;
            try { (void)vf::euclidean_distance({bad, 0.0f}, {1.0f, 0.0f}); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);

            threw = false;
            try { (void)vf::cosine_similarity({bad, 0.0f}, {1.0f, 0.0f}); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
        }

        // Move operations preserve storage versions and contents.
        vf::VectorStorage move_source(2);
        move_source.insert(1, {1.0f, 0.0f});
        move_source.insert(2, {0.0f, 1.0f});
        const auto move_version = move_source.version();
        vf::VectorStorage move_constructed(std::move(move_source));
        CHECK(move_constructed.version() == move_version);
        CHECK(move_constructed.size() == 2);
        CHECK(move_source.version() == 0);
        vf::VectorStorage move_assigned(1);
        move_assigned.insert(99, {1.0f});
        move_assigned = std::move(move_constructed);
        CHECK(move_assigned.version() == move_version);
        CHECK(move_assigned.size() == 2);
        CHECK(move_constructed.version() == 0);

        // Snapshot records and version are captured as one consistent state.
        const auto atomic_snapshot = move_assigned.snapshot_with_version();
        CHECK(atomic_snapshot.version == move_assigned.version());
        CHECK(atomic_snapshot.records.size() == move_assigned.size());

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
        CHECK(hnsw.max_level() == -1);
        hnsw.build(database);
        const auto hnsw_before = hnsw.search(database, {1, 0, 0}, 2, 8);
        CHECK(hnsw_before.size() == 2);
        CHECK(hnsw_before[0].id == 10);
        CHECK(hnsw.max_level() >= 0);
        CHECK(hnsw.memory_bytes() > 0);

        vf::LSHIndex unbuilt_lsh(3, 8, 8);
        threw = false;
        try { (void)unbuilt_lsh.search(database, {1, 0, 0}, 3); }
        catch (const std::logic_error&) { threw = true; }
        CHECK(threw);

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
        // HNSW must reject incompatible search metrics and preserve metric across save/load.
        threw = false;
        try { (void)hnsw.search(database, {1, 0, 0}, 2, 8, vf::Metric::Euclidean); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);

        CHECK(database.erase(14));
        CHECK(!database.get(14).has_value());
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        const float inf_val = std::numeric_limits<float>::infinity();
        for (const float bad : {nan_val, inf_val, -inf_val}) {
            threw = false;
            try { database.insert(99, {bad, 0.0f, 0.0f}); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);

            threw = false;
            try { database.bulk_insert({{99, {0.0f, bad, 0.0f}}}); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);

            threw = false;
            try { (void)vf::brute_force_search(database, {bad, 0.0f, 0.0f}, 1); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);

            threw = false;
            try { (void)hnsw.search(database, {bad, 0.0f, 0.0f}, 1); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
        }

        vf::HNSWIndex euc_hnsw(3, 3, 12, 17);
        euc_hnsw.build(database, vf::Metric::Euclidean);
        const auto euc_file = folder / "vectorforge_test_euc.hnsw";
        euc_hnsw.save(euc_file);
        vf::HNSWIndex loaded_euc_hnsw(3, 3, 12, 17);
        loaded_euc_hnsw.load(euc_file);
        const auto euc_res = loaded_euc_hnsw.search(database, {1, 0, 0}, 2, 8, vf::Metric::Euclidean);
        CHECK(euc_res.size() == 2);
        threw = false;
        try { (void)loaded_euc_hnsw.search(database, {1, 0, 0}, 2, 8, vf::Metric::Cosine); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
        std::filesystem::remove(euc_file);

        // Erasing vectors from storage makes a previously built HNSW index stale.
        vf::VectorStorage del_storage(3);
        for (vf::VectorId id = 1; id <= 10; ++id) {
            del_storage.insert(id, {1.0f, static_cast<float>(id) * 0.05f, 0.0f});
        }
        vf::HNSWIndex del_hnsw(3, 3, 12, 17);
        del_hnsw.build(del_storage, vf::Metric::Euclidean);
        CHECK(del_storage.erase(1));
        CHECK(del_storage.erase(2));
        threw = false;
        try {
            (void)del_hnsw.search(del_storage, {1.0f, 0.0f, 0.0f}, 5, 16, vf::Metric::Euclidean);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("rebuild required") != std::string::npos;
        }
        CHECK(threw);

        // Larger dataset (500 vectors): HNSW recall should improve with higher efSearch.
        vf::VectorStorage med(16);
        std::vector<vf::VectorRecord> med_batch;
        med_batch.reserve(500);
        for (std::size_t i = 0; i < 500; ++i) {
            std::vector<float> v(16, 0.0f);
            v[i % 16] = 1.0f;
            v[(i + 3) % 16] = static_cast<float>((i * 7) % 19) / 20.0f;
            v[(i + 7) % 16] = static_cast<float>((i * 11) % 17) / 25.0f;
            med_batch.push_back({i + 1, std::move(v)});
        }
        med.bulk_insert(std::move(med_batch));
        vf::HNSWIndex med_hnsw(16, 8, 64, 42);
        med_hnsw.build(med, vf::Metric::Cosine);
        std::vector<float> med_q(16, 0.0f);
        med_q[0] = 1.0f;
        med_q[3] = 0.5f;
        med_q[7] = 0.3f;
        const auto med_exact = vf::brute_force_search(med, med_q, 10, vf::Metric::Cosine);
        const double r_low = recall_at_k(med_exact, med_hnsw.search(med, med_q, 10, 16, vf::Metric::Cosine));
        const double r_high = recall_at_k(med_exact, med_hnsw.search(med, med_q, 10, 128, vf::Metric::Cosine));
        CHECK(r_high >= r_low);
        CHECK(r_high >= 0.8);

        // Problem 2 regression: 5,000 vectors, 32D, 20 clusters (centres 10*N(0,1), noise N(0,1), seed 1),
        // 100 independent queries, M=12, efConstruction=100, efSearch=64: L2 >= 0.93, Cosine >= 0.97.
        {
            std::mt19937 gen(1);
            std::normal_distribution<float> center_dist(0.0f, 10.0f);
            std::normal_distribution<float> noise_dist(0.0f, 1.0f);
            std::vector<std::vector<float>> centers(20, std::vector<float>(32));
            for (auto& c : centers) {
                for (float& v : c) v = center_dist(gen);
            }
            vf::VectorStorage cdb(32);
            std::vector<vf::VectorRecord> crecs;
            crecs.reserve(5000);
            for (std::size_t i = 0; i < 5000; ++i) {
                const auto& c = centers[i % 20];
                std::vector<float> v(32);
                for (std::size_t d = 0; d < 32; ++d) v[d] = c[d] + noise_dist(gen);
                crecs.push_back({i + 1, std::move(v)});
            }
            cdb.bulk_insert(std::move(crecs));

            std::vector<std::vector<float>> cqueries(100, std::vector<float>(32));
            for (std::size_t q = 0; q < 100; ++q) {
                const auto& c = centers[q % 20];
                for (std::size_t d = 0; d < 32; ++d) cqueries[q][d] = c[d] + noise_dist(gen);
            }

            for (const auto metric : {vf::Metric::Euclidean, vf::Metric::Cosine}) {
                vf::HNSWIndex chnsw(32, 12, 100, 17);
                chnsw.build(cdb, metric);
                double total_recall = 0.0;
                for (const auto& q : cqueries) {
                    const auto exact_res = vf::brute_force_search(cdb, q, 10, metric);
                    const auto approx_res = chnsw.search(cdb, q, 10, 64, metric);
                    total_recall += recall_at_k(exact_res, approx_res);
                }
                const double avg_recall = total_recall / 100.0;
                if (metric == vf::Metric::Euclidean) {
                    CHECK(avg_recall >= 0.93);
                } else {
                    CHECK(avg_recall >= 0.97);
                }
            }
        }

        // Corrupted/truncated persistence files must be rejected without corrupting live indexes.
        {
            const auto bad_file = folder / "vectorforge_corrupt.bin";
            {
                std::ofstream out(bad_file, std::ios::binary);
                out << "BADMAGIC";
            }

            vf::IVFIndex ivf_bad(3, 2, 15);
            threw = false;
            try { ivf_bad.load(bad_file); } catch (const std::runtime_error&) { threw = true; }
            CHECK(threw);

            vf::HNSWIndex hnsw_bad(3, 3, 12, 17);
            threw = false;
            try { hnsw_bad.load(bad_file); } catch (const std::runtime_error&) { threw = true; }
            CHECK(threw);

            vf::LSHIndex lsh_bad(3, 8, 8);
            threw = false;
            try { lsh_bad.load(bad_file); } catch (const std::runtime_error&) { threw = true; }
            CHECK(threw);

            std::filesystem::remove(bad_file);
        }
        {
            std::mt19937 gen(12345);
            std::normal_distribution<float> center_dist(0.0f, 5.0f);
            std::normal_distribution<float> noise_dist(0.0f, 0.3f);
            std::vector<std::vector<float>> centers(20, std::vector<float>(32));
            for (auto& c : centers) {
                for (float& v : c) v = center_dist(gen);
            }
            vf::VectorStorage clustered(32);
            std::vector<vf::VectorRecord> crecs;
            crecs.reserve(5000);
            for (std::size_t i = 0; i < 5000; ++i) {
                const auto& c = centers[i % 20];
                std::vector<float> v(32);
                for (std::size_t d = 0; d < 32; ++d) {
                    v[d] = c[d] + noise_dist(gen);
                }
                crecs.push_back({i + 1, std::move(v)});
            }
            clustered.bulk_insert(std::move(crecs));

            for (const auto metric : {vf::Metric::Cosine, vf::Metric::Euclidean}) {
                vf::HNSWIndex chnsw(32, 12, 100, 17);
                chnsw.build(clustered, metric);
                std::size_t self_hits = 0;
                const auto snap = clustered.snapshot();
                for (std::size_t i = 0; i < 200; ++i) {
                    const auto res = chnsw.search(clustered, snap[i].values, 10, 200, metric);
                    for (const auto& r : res) {
                        if (r.id == snap[i].id) {
                            ++self_hits;
                            break;
                        }
                    }
                }
                CHECK(self_hits >= 190);
            }
        }
        {
            vf::VectorStorage stale_db(3);
            stale_db.insert(10, {1.0f, 0.0f, 0.0f});
            stale_db.insert(11, {0.0f, 1.0f, 0.0f});
            vf::HNSWIndex stale_hnsw(3, 3, 12, 17);
            stale_hnsw.build(stale_db, vf::Metric::Cosine);
            CHECK(stale_db.erase(10));
            stale_db.insert(10, {0.0f, 0.0f, 1.0f});
            threw = false;
            try {
                (void)stale_hnsw.search(stale_db, {1.0f, 0.0f, 0.0f}, 1);
            } catch (const std::runtime_error& e) {
                threw = std::string(e.what()).find("rebuild required") != std::string::npos;
            }
            CHECK(threw);
        }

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
