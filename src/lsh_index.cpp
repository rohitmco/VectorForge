#include "vectorforge/lsh_index.hpp"

#include <algorithm>
#include <random>
#include <fstream>
#include <unordered_set>

namespace vf {

LSHIndex::LSHIndex(std::size_t dimension,
                   std::size_t tables,
                   std::size_t bits,
                   std::uint32_t seed)
    : dimension_(dimension), tables_(tables), bits_(bits) {
    if (dimension == 0 || tables == 0 || bits == 0 || bits > 63) {
        throw std::invalid_argument("invalid LSH parameters");
    }

    // Each table gets its own set of random hyperplanes.
    std::mt19937 generator(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    planes_.resize(tables_);
    buckets_.resize(tables_);
    for (auto& table : planes_) {
        table.resize(bits_, std::vector<float>(dimension_));
        for (auto& plane : table) {
            for (float& value : plane) {
                value = normal(generator);
            }
        }
    }
}

std::uint64_t LSHIndex::hash(
    const std::vector<float>& values,
    const std::vector<std::vector<float>>& planes) const {
    std::uint64_t signature = 0;

    for (std::size_t bit = 0; bit < planes.size(); ++bit) {
        if (dot_product(values, planes[bit]) >= 0.0f) {
            signature |= (1ULL << bit);
        }
    }
    return signature;
}

void LSHIndex::build(const VectorStorage& storage) {
    if (storage.dimension() != dimension_) {
        throw std::invalid_argument("dimension mismatch");
    }

    const auto snapshot = storage.snapshot_with_version();
    for (auto& table : buckets_) {
        table.clear();
    }

    for (const auto& record : snapshot.records) {
        for (std::size_t table = 0; table < tables_; ++table) {
            const auto signature = hash(record.values, planes_[table]);
            buckets_[table][signature].push_back(record.id);
        }
    }
    built_version_ = snapshot.version;
    built_ = true;
}

std::vector<SearchResult> LSHIndex::search(const VectorStorage& storage,
                                           const std::vector<float>& query,
                                           std::size_t k,
                                           Metric metric) const {
    validate_vector(query, dimension_);
    if (!built_) throw std::logic_error("LSH index has not been built");
    if (storage.version() != built_version_) {
        throw std::runtime_error("LSH index is stale: rebuild required");
    }
    if (k == 0) {
        return {};
    }

    // Combine candidates from matching buckets and remove duplicate IDs.
    std::unordered_set<VectorId> candidate_ids;
    for (std::size_t table = 0; table < tables_; ++table) {
        const auto signature = hash(query, planes_[table]);
        const auto found = buckets_[table].find(signature);
        if (found != buckets_[table].end()) {
            candidate_ids.insert(found->second.begin(), found->second.end());
        }
    }

    std::vector<SearchResult> results;
    for (const VectorId id : candidate_ids) {
        const auto record = storage.get(id);
        if (record) {
            results.push_back({id, score(query, record->values, metric)});
        }
    }

    const std::size_t result_count = std::min(k, results.size());
    std::partial_sort(
        results.begin(), results.begin() + static_cast<std::ptrdiff_t>(result_count),
        results.end(),
        [](const SearchResult& first, const SearchResult& second) {
            return first.score > second.score;
        });
    results.resize(result_count);
    return results;
}



std::size_t LSHIndex::memory_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const auto& table : planes_) {
        bytes += table.capacity() * sizeof(std::vector<float>);
        for (const auto& plane : table) bytes += plane.capacity() * sizeof(float);
    }
    for (const auto& table : buckets_) {
        for (const auto& [signature, ids] : table) {
            (void)signature;
            bytes += sizeof(std::uint64_t) + ids.capacity() * sizeof(VectorId) + 32;
        }
    }
    return bytes;
}

void LSHIndex::save(const std::filesystem::path& path) const {
    if (!built_) throw std::logic_error("cannot save an unbuilt LSH index");
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open LSH output file");
    const std::uint64_t magic = 0x56464c5348303031ULL;
    const std::uint64_t dimension = dimension_, tables = tables_, bits = bits_;
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
    out.write(reinterpret_cast<const char*>(&tables), sizeof(tables));
    out.write(reinterpret_cast<const char*>(&bits), sizeof(bits));
    out.write(reinterpret_cast<const char*>(&built_version_), sizeof(built_version_));
    for (std::size_t table = 0; table < tables_; ++table) {
        for (const auto& plane : planes_[table]) {
            out.write(reinterpret_cast<const char*>(plane.data()),
                      static_cast<std::streamsize>(dimension_ * sizeof(float)));
        }
        const std::uint64_t bucket_count = buckets_[table].size();
        out.write(reinterpret_cast<const char*>(&bucket_count), sizeof(bucket_count));
        for (const auto& [signature, ids] : buckets_[table]) {
            const std::uint64_t id_count = ids.size();
            out.write(reinterpret_cast<const char*>(&signature), sizeof(signature));
            out.write(reinterpret_cast<const char*>(&id_count), sizeof(id_count));
            for (const auto id : ids) out.write(reinterpret_cast<const char*>(&id), sizeof(id));
        }
    }
    if (!out) throw std::runtime_error("failed writing LSH index");
}

void LSHIndex::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open LSH index file");
    std::uint64_t magic = 0, dimension = 0, tables = 0, bits = 0, built_version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
    in.read(reinterpret_cast<char*>(&tables), sizeof(tables));
    in.read(reinterpret_cast<char*>(&bits), sizeof(bits));
    in.read(reinterpret_cast<char*>(&built_version), sizeof(built_version));
    if (!in || magic != 0x56464c5348303031ULL || dimension != dimension_ ||
        tables != tables_ || bits != bits_) {
        throw std::runtime_error("invalid LSH index file or incompatible parameters");
    }
    auto planes = planes_;
    std::vector<std::unordered_map<std::uint64_t, std::vector<VectorId>>> buckets(tables_);
    for (std::size_t table = 0; table < tables_; ++table) {
        for (auto& plane : planes[table]) {
            in.read(reinterpret_cast<char*>(plane.data()),
                    static_cast<std::streamsize>(dimension_ * sizeof(float)));
            if (!in) throw std::runtime_error("truncated LSH plane data");
            for (const float v : plane) {
                if (!std::isfinite(v)) throw std::runtime_error("non-finite LSH plane value");
            }
        }
        std::uint64_t bucket_count = 0;
        in.read(reinterpret_cast<char*>(&bucket_count), sizeof(bucket_count));
        if (!in || bucket_count > (1ULL << std::min<std::size_t>(bits_, 20))) {
            throw std::runtime_error("invalid LSH bucket count");
        }
        for (std::uint64_t b = 0; b < bucket_count; ++b) {
            std::uint64_t signature = 0, id_count = 0;
            in.read(reinterpret_cast<char*>(&signature), sizeof(signature));
            in.read(reinterpret_cast<char*>(&id_count), sizeof(id_count));
            if (!in || id_count > 100000000 ||
                (bits_ < 64 && signature >= (1ULL << bits_)))
                throw std::runtime_error("invalid LSH bucket");
            auto& ids = buckets[table][signature];
            ids.resize(static_cast<std::size_t>(id_count));
            for (auto& id : ids) in.read(reinterpret_cast<char*>(&id), sizeof(id));
            if (!in) throw std::runtime_error("truncated LSH index file");
        }
    }
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("unexpected trailing LSH data");
    planes_ = std::move(planes);
    buckets_ = std::move(buckets);
    built_version_ = built_version;
    built_ = true;
}

} // namespace vf
