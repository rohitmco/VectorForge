#include "vectorforge/vectorforge.hpp"
#include <algorithm>
#include <charconv>
#include <limits>

#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <cstring>
#include <string_view>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace {

using Clock = std::chrono::steady_clock;

std::size_t parse_positive_size(const char* text, const char* field) {
    const std::string_view input(text);
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
    if (input.empty() || error != std::errc{} || end != input.data() + input.size() ||
        value == 0 || value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(std::string("invalid positive ") + field + ": " + input.data());
    }
    return static_cast<std::size_t>(value);
}

double elapsed_ms(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

double recall_at_k(const std::vector<vf::SearchResult>& exact,
                   const std::vector<vf::SearchResult>& approximate) {
    std::unordered_set<vf::VectorId> exact_ids;
    for (const auto& result : exact) {
        exact_ids.insert(result.id);
    }

    std::size_t matches = 0;
    for (const auto& result : approximate) {
        if (exact_ids.contains(result.id)) {
            ++matches;
        }
    }

    if (exact.empty()) return 0.0;
    return static_cast<double>(matches) / exact.size();
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: vf_benchmark <count> <dimension> <output.csv> [queries=20] [ef_search_list=64]\n";
        return 2;
    }

    std::size_t count = 0;
    std::size_t dimension = 0;
    std::size_t query_count = 0;
    std::vector<std::size_t> ef_values;
    try {
        count = parse_positive_size(argv[1], "count");
        dimension = parse_positive_size(argv[2], "dimension");
        query_count = argc > 4 ? parse_positive_size(argv[4], "query count") : 20;
        if (argc > 5) {
            const std::string_view list(argv[5]);
            std::size_t begin = 0;
            while (begin < list.size()) {
                const auto comma = list.find(',', begin);
                const auto end = comma == std::string_view::npos ? list.size() : comma;
                if (end == begin) throw std::invalid_argument("empty ef_search value");
                const std::string token(list.substr(begin, end - begin));
                ef_values.push_back(parse_positive_size(token.c_str(), "ef_search"));
                if (comma == std::string_view::npos) break;
                begin = comma + 1;
                if (begin == list.size()) throw std::invalid_argument("trailing comma in ef_search list");
            }
            std::sort(ef_values.begin(), ef_values.end());
            ef_values.erase(std::unique(ef_values.begin(), ef_values.end()), ef_values.end());
        } else {
            ef_values.push_back(64);
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\x5cn';
        return 2;
    }
    if (count > std::numeric_limits<std::size_t>::max() / dimension ||
        count * dimension > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        std::cerr << "dataset size overflows addressable memory\x5cn";
        return 2;
    }

    constexpr std::size_t k = 10;

    if (count == 0 || dimension == 0 || query_count == 0 || ef_values.empty()) {
        std::cerr << "count, dimension, query count and ef_search must be positive\n";
        return 2;
    }

    // A fixed seed makes the generated dataset repeatable.
    std::mt19937 generator(42);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    vf::VectorStorage database(dimension);
    std::vector<vf::VectorRecord> records;
    records.reserve(count);

    for (std::size_t id = 0; id < count; ++id) {
        std::vector<float> values(dimension);
        for (float& value : values) {
            value = normal(generator);
        }
        records.push_back({id, std::move(values)});
    }

    const auto storage_start = Clock::now();
    database.bulk_insert(std::move(records));
    const auto storage_finish = Clock::now();

    std::vector<std::vector<float>> queries(
        query_count, std::vector<float>(dimension));
    for (auto& query : queries) {
        for (float& value : query) {
            value = normal(generator);
        }
    }

    // Build the three approximate indexes once before measuring query latency.
    vf::IVFIndex ivf(dimension, std::min<std::size_t>(16, count), 3);
    const auto ivf_start = Clock::now();
    ivf.build(database);
    const auto ivf_finish = Clock::now();

    vf::HNSWIndex graph(dimension, 12, 100);
    const auto graph_start = Clock::now();
    graph.build(database);
    const auto graph_finish = Clock::now();

    vf::LSHIndex lsh(dimension, 16, 8);
    const auto lsh_start = Clock::now();
    lsh.build(database);
    const auto lsh_finish = Clock::now();

    std::vector<double> exact_times, ivf_times, lsh_times;
    exact_times.reserve(query_count);
    ivf_times.reserve(query_count);
    lsh_times.reserve(query_count);
    double ivf_recall = 0.0;
    double lsh_recall = 0.0;
    std::vector<std::vector<vf::SearchResult>> exact_all;
    exact_all.reserve(query_count);

    for (const auto& query : queries) {
        auto start = Clock::now();
        const auto exact = vf::brute_force_search(
            database, query, k, vf::Metric::Cosine);
        auto finish = Clock::now();
        exact_times.push_back(elapsed_ms(start, finish));

        start = Clock::now();
        const auto ivf_results = ivf.search(
            database, query, k, 4, vf::Metric::Cosine);
        finish = Clock::now();
        ivf_times.push_back(elapsed_ms(start, finish));
        ivf_recall += recall_at_k(exact, ivf_results);

        start = Clock::now();
        const auto lsh_results = lsh.search(
            database, query, k, vf::Metric::Cosine);
        finish = Clock::now();
        lsh_times.push_back(elapsed_ms(start, finish));
        lsh_recall += recall_at_k(exact, lsh_results);

        exact_all.push_back(exact);
    }

    const auto average = [](const std::vector<double>& values) {
        double total = 0.0;
        for (double value : values) total += value;
        return total / values.size();
    };
    const auto percentile = [](std::vector<double> values, double fraction) {
        std::sort(values.begin(), values.end());
        const auto index = static_cast<std::size_t>(
            std::ceil(fraction * static_cast<double>(values.size()))) - 1;
        return values[std::min(index, values.size() - 1)];
    };

    std::ofstream output(argv[3]);
    if (!output) {
        std::cerr << "cannot open output CSV file\n";
        return 1;
    }

    output << "vectors,dimension,query_count,hnsw_ef_search,storage_build_ms,ivf_build_ms,"
              "hnsw_build_ms,lsh_build_ms,exact_query_avg_ms,ivf_query_avg_ms,"
              "hnsw_query_avg_ms,lsh_query_avg_ms,exact_query_p95_ms,"
              "ivf_query_p95_ms,hnsw_query_p95_ms,lsh_query_p95_ms,"
              "ivf_recall_at_10,hnsw_recall_at_10,lsh_recall_at_10,"
              "raw_vector_bytes,ivf_index_bytes,hnsw_index_bytes,lsh_index_bytes\n";

    for (const std::size_t ef_search : ef_values) {
        std::vector<double> graph_times;
        graph_times.reserve(query_count);
        double graph_recall = 0.0;
        for (std::size_t q = 0; q < query_count; ++q) {
            const auto start = Clock::now();
            const auto graph_results = graph.search(
                database, queries[q], k, ef_search, vf::Metric::Cosine);
            const auto finish = Clock::now();
            graph_times.push_back(elapsed_ms(start, finish));
            graph_recall += recall_at_k(exact_all[q], graph_results);
        }

        output << count << ',' << dimension << ',' << query_count << ',' << ef_search << ','
               << elapsed_ms(storage_start, storage_finish) << ','
               << elapsed_ms(ivf_start, ivf_finish) << ','
               << elapsed_ms(graph_start, graph_finish) << ','
               << elapsed_ms(lsh_start, lsh_finish) << ','
               << average(exact_times) << ',' << average(ivf_times) << ','
               << average(graph_times) << ',' << average(lsh_times) << ','
               << percentile(exact_times, 0.95) << ','
               << percentile(ivf_times, 0.95) << ','
               << percentile(graph_times, 0.95) << ','
               << percentile(lsh_times, 0.95) << ','
               << ivf_recall / query_count << ','
               << graph_recall / query_count << ','
               << lsh_recall / query_count << ','
               << count * dimension * sizeof(float) << ','
               << ivf.memory_bytes() << ',' << graph.memory_bytes() << ','
               << lsh.memory_bytes() << '\n';
    }

    std::cout << "Wrote benchmark results to " << argv[3] << '\n';
    return 0;
}
