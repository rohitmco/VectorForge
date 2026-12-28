#include "vectorforge/vectorforge.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

std::uint64_t parse_u64(std::string_view text, const char* field_name) {
    if (text.empty()) {
        throw std::invalid_argument(std::string(field_name) + " must not be empty");
    }
    std::uint64_t value = 0;
    const auto* begin = text.data();
    const auto* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        throw std::invalid_argument(std::string("invalid ") + field_name + ": '" + std::string(text) + "'");
    }
    return value;
}

std::size_t parse_positive_size(std::string_view text, const char* field_name) {
    const std::uint64_t value = parse_u64(text, field_name);
    if (value == 0) {
        throw std::invalid_argument(std::string(field_name) + " must be greater than 0");
    }
    return static_cast<std::size_t>(value);
}

float parse_float(const std::string& text) {
    if (text.empty()) {
        throw std::invalid_argument("vector element must not be empty");
    }
    std::size_t pos = 0;
    float value = 0.0f;
    try {
        value = std::stof(text, &pos);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid float value: '" + text + "'");
    }
    if (pos != text.size() || !std::isfinite(value)) {
        throw std::invalid_argument("invalid or non-finite float value: '" + text + "'");
    }
    return value;
}

std::vector<float> parse_vector(const std::string& text) {
    if (text.empty()) {
        throw std::invalid_argument("vector must not be empty");
    }
    std::vector<float> values;
    std::stringstream stream(text);
    std::string value;

    while (std::getline(stream, value, ',')) {
        values.push_back(parse_float(value));
    }
    if (text.back() == ',') {
        throw std::invalid_argument("trailing comma in vector");
    }
    vf::validate_vector(values);
    return values;
}

vf::Metric parse_metric(const std::string& name) {
    if (name == "cosine") return vf::Metric::Cosine;
    if (name == "dot") return vf::Metric::DotProduct;
    if (name == "euclidean") return vf::Metric::Euclidean;
    throw std::invalid_argument("metric must be cosine, dot or euclidean");
}

void print_usage() {
    std::cout
        << "VectorForge command line tool\n"
        << "  vf_cli import <csv> <collection.vf> <dimension>\n"
        << "  vf_cli query <collection.vf> <metric> <k> <query-vector>\n"
        << "  vf_cli info <collection.vf>\n"
        << "  vf_cli ivf-build <collection.vf> <index.ivf> <clusters>\n"
        << "  vf_cli ivf-query <collection.vf> <index.ivf> <clusters> <metric> <k> <probes> <query-vector>\n"
        << "  vf_cli hnsw-build <collection.vf> <index.hnsw> [metric=cosine]\n"
        << "  vf_cli hnsw-query <collection.vf> <index.hnsw> <metric> <k> <ef-search> <query-vector>\n"
        << "  vf_cli lsh-build <collection.vf> <index.lsh>\n"
        << "  vf_cli lsh-query <collection.vf> <index.lsh> <metric> <k> <query-vector>\n\n"
        << "CSV format: id,value1,value2,... (no header)\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 0;
        }

        const std::string command = argv[1];

        if (command == "import" && argc == 5) {
            const auto dimension = parse_positive_size(argv[4], "dimension");
            vf::VectorStorage storage(dimension);
            std::ifstream input(argv[2]);
            if (!input) {
                throw std::runtime_error("cannot open CSV file");
            }

            std::vector<vf::VectorRecord> records;
            std::string line;
            while (std::getline(input, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;

                std::stringstream row(line);
                std::string id_text;
                std::string vector_text;
                if (!std::getline(row, id_text, ',') || !std::getline(row, vector_text)) {
                    throw std::invalid_argument("invalid CSV row: expected id,v1,v2,...");
                }
                records.push_back({parse_u64(id_text, "vector ID"), parse_vector(vector_text)});
            }

            storage.bulk_insert(std::move(records));
            vf::save_storage(storage, argv[3]);
            std::cout << "Imported " << storage.size() << " vectors.\n";
            return 0;
        }

        if (command == "query" && argc == 6) {
            const auto storage = vf::load_storage(argv[2]);
            const auto query = parse_vector(argv[5]);
            const auto k = parse_positive_size(argv[4], "k");
            const auto results = vf::brute_force_search(
                storage, query, k, parse_metric(argv[3]));

            for (const auto& result : results) {
                std::cout << result.id << ',' << result.score << '\n';
            }
            return 0;
        }

        if (command == "info" && argc == 3) {
            const auto storage = vf::load_storage(argv[2]);
            std::cout << "vectors=" << storage.size()
                      << " dimension=" << storage.dimension() << '\n';
            return 0;
        }

        if (command == "ivf-build" && argc == 5) {
            const auto storage = vf::load_storage(argv[2]);
            vf::IVFIndex index(storage.dimension(), parse_positive_size(argv[4], "clusters"));
            index.build(storage);
            index.save(argv[3]);
            std::cout << "Saved IVF index with " << index.cluster_count() << " clusters.\n";
            return 0;
        }
        if (command == "ivf-query" && argc == 9) {
            const auto storage = vf::load_storage(argv[2]);
            vf::IVFIndex index(storage.dimension(), parse_positive_size(argv[4], "clusters"));
            index.load(argv[3]);
            const auto results = index.search(storage, parse_vector(argv[8]),
                parse_positive_size(argv[6], "k"),
                parse_positive_size(argv[7], "probes"),
                parse_metric(argv[5]));
            for (const auto& result : results) std::cout << result.id << ',' << result.score << '\n';
            return 0;
        }
        if (command == "hnsw-build" && (argc == 4 || argc == 5)) {
            const auto storage = vf::load_storage(argv[2]);
            vf::HNSWIndex index(storage.dimension(), 12, 100);
            index.build(storage, argc == 5 ? parse_metric(argv[4]) : vf::Metric::Cosine);
            index.save(argv[3]);
            std::cout << "Saved multilayer HNSW index with " << index.size() << " nodes.\n";
            return 0;
        }
        if (command == "hnsw-query" && argc == 8) {
            const auto storage = vf::load_storage(argv[2]);
            vf::HNSWIndex index(storage.dimension(), 12, 100);
            index.load(argv[3]);
            const auto results = index.search(storage, parse_vector(argv[7]),
                parse_positive_size(argv[5], "k"),
                parse_positive_size(argv[6], "ef-search"),
                parse_metric(argv[4]));
            for (const auto& result : results) std::cout << result.id << ',' << result.score << '\n';
            return 0;
        }
        if (command == "lsh-build" && argc == 4) {
            const auto storage = vf::load_storage(argv[2]);
            vf::LSHIndex index(storage.dimension(), 16, 8);
            index.build(storage);
            index.save(argv[3]);
            std::cout << "Saved LSH index.\n";
            return 0;
        }
        if (command == "lsh-query" && argc == 7) {
            const auto storage = vf::load_storage(argv[2]);
            vf::LSHIndex index(storage.dimension(), 16, 8);
            index.load(argv[3]);
            const auto results = index.search(storage, parse_vector(argv[6]),
                parse_positive_size(argv[5], "k"),
                parse_metric(argv[4]));
            for (const auto& result : results) std::cout << result.id << ',' << result.score << '\n';
            return 0;
        }

        print_usage();
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
