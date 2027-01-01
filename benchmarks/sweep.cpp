#include "vectorforge/vectorforge.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

double recall_at_k(const std::vector<vf::SearchResult>& exact,
                   const std::vector<vf::SearchResult>& approx) {
    if (exact.empty()) return 0.0;
    std::unordered_set<vf::VectorId> ids;
    for (const auto& r : exact) ids.insert(r.id);
    std::size_t hits = 0;
    for (const auto& r : approx) {
        if (ids.contains(r.id)) ++hits;
    }
    return static_cast<double>(hits) / static_cast<double>(exact.size());
}

double average(const std::vector<double>& v) {
    double sum = 0.0;
    for (double x : v) sum += x;
    return sum / static_cast<double>(v.size());
}

double p95(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t idx = static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(v.size()))) - 1;
    return v[std::min(idx, v.size() - 1)];
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: vf_sweep <count> <output_dir> [queries=100] [repeats=3]\n";
        return 2;
    }

    const std::size_t count = std::stoull(argv[1]);
    const std::string out_dir = argv[2];
    const std::size_t query_count = argc > 3 ? std::stoull(argv[3]) : 100;
    const std::size_t repeats = argc > 4 ? std::stoull(argv[4]) : 3;
    constexpr std::size_t dim = 128;
    constexpr std::size_t k = 10;

    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    vf::VectorStorage db(dim);
    std::vector<vf::VectorRecord> records;
    records.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::vector<float> vals(dim);
        for (float& x : vals) x = dist(gen);
        records.push_back({i + 1, std::move(vals)});
    }
    db.bulk_insert(std::move(records));

    std::vector<std::vector<float>> queries(query_count, std::vector<float>(dim));
    for (auto& q : queries) {
        for (float& x : q) x = dist(gen);
    }

    std::vector<std::vector<vf::SearchResult>> exact_all;
    exact_all.reserve(query_count);
    for (const auto& q : queries) {
        exact_all.push_back(vf::brute_force_search(db, q, k, vf::Metric::Cosine));
    }

    // 1. HNSW sweep
    {
        std::ofstream out(out_dir + "/hnsw_sweep_" + std::to_string(count) + ".csv");
        out << "vectors,dimension,queries,M,efConstruction,efSearch,build_ms,avg_ms,p95_ms,recall_at_10,index_bytes\n";
        for (const std::size_t M : {8, 12, 24}) {
            for (const std::size_t efc : {100, 200}) {
                vf::HNSWIndex hnsw(dim, M, efc, 17);
                const auto b0 = Clock::now();
                hnsw.build(db, vf::Metric::Cosine);
                const auto b1 = Clock::now();
                const double build_ms = elapsed_ms(b0, b1);

                for (const std::size_t efs : {64, 128, 256, 512}) {
                    std::vector<double> times;
                    times.reserve(query_count * repeats);
                    double rec_sum = 0.0;
                    for (std::size_t r = 0; r < repeats; ++r) {
                        for (std::size_t q = 0; q < query_count; ++q) {
                            const auto t0 = Clock::now();
                            const auto res = hnsw.search(db, queries[q], k, efs, vf::Metric::Cosine);
                            const auto t1 = Clock::now();
                            times.push_back(elapsed_ms(t0, t1));
                            if (r == 0) rec_sum += recall_at_k(exact_all[q], res);
                        }
                    }
                    out << count << ',' << dim << ',' << query_count << ','
                        << M << ',' << efc << ',' << efs << ','
                        << build_ms << ',' << average(times) << ',' << p95(times) << ','
                        << (rec_sum / query_count) << ',' << hnsw.memory_bytes() << '\n';
                }
            }
        }
    }

    // 2. IVF sweep (clusters = 64)
    {
        std::ofstream out(out_dir + "/ivf_sweep_" + std::to_string(count) + ".csv");
        out << "vectors,dimension,queries,clusters,nprobe,build_ms,avg_ms,p95_ms,recall_at_10,index_bytes\n";
        const std::size_t clusters = std::min<std::size_t>(64, count);
        vf::IVFIndex ivf(dim, clusters, 10, 42);
        const auto b0 = Clock::now();
        ivf.build(db);
        const auto b1 = Clock::now();
        const double build_ms = elapsed_ms(b0, b1);

        for (const std::size_t nprobe : {1, 4, 8, 16, 32, 64}) {
            std::vector<double> times;
            times.reserve(query_count * repeats);
            double rec_sum = 0.0;
            for (std::size_t r = 0; r < repeats; ++r) {
                for (std::size_t q = 0; q < query_count; ++q) {
                    const auto t0 = Clock::now();
                    const auto res = ivf.search(db, queries[q], k, nprobe, vf::Metric::Cosine);
                    const auto t1 = Clock::now();
                    times.push_back(elapsed_ms(t0, t1));
                    if (r == 0) rec_sum += recall_at_k(exact_all[q], res);
                }
            }
            out << count << ',' << dim << ',' << query_count << ','
                << clusters << ',' << nprobe << ','
                << build_ms << ',' << average(times) << ',' << p95(times) << ','
                << (rec_sum / query_count) << ',' << ivf.memory_bytes() << '\n';
        }
    }

    // 3. LSH sweep
    {
        std::ofstream out(out_dir + "/lsh_sweep_" + std::to_string(count) + ".csv");
        out << "vectors,dimension,queries,tables,bits,build_ms,avg_ms,p95_ms,recall_at_10,index_bytes\n";
        for (const std::size_t tables : {4, 8, 16, 32}) {
            for (const std::size_t bits : {8, 12}) {
                vf::LSHIndex lsh(dim, tables, bits, 31);
                const auto b0 = Clock::now();
                lsh.build(db);
                const auto b1 = Clock::now();
                const double build_ms = elapsed_ms(b0, b1);

                std::vector<double> times;
                times.reserve(query_count * repeats);
                double rec_sum = 0.0;
                for (std::size_t r = 0; r < repeats; ++r) {
                    for (std::size_t q = 0; q < query_count; ++q) {
                        const auto t0 = Clock::now();
                        const auto res = lsh.search(db, queries[q], k, vf::Metric::Cosine);
                        const auto t1 = Clock::now();
                        times.push_back(elapsed_ms(t0, t1));
                        if (r == 0) rec_sum += recall_at_k(exact_all[q], res);
                    }
                }
                out << count << ',' << dim << ',' << query_count << ','
                    << tables << ',' << bits << ','
                    << build_ms << ',' << average(times) << ',' << p95(times) << ','
                    << (rec_sum / query_count) << ',' << lsh.memory_bytes() << '\n';
            }
        }
    }

    std::cout << "Wrote sweeps for " << count << " vectors to " << out_dir << '\n';
    return 0;
}
