#include "vectorforge/ivf_index.hpp"

#include <algorithm>
#include <limits>
#include <random>
#include <fstream>

namespace vf {

IVFIndex::IVFIndex(std::size_t dimension,
                   std::size_t clusters,
                   std::size_t iterations,
                   std::uint32_t seed)
    : dimension_(dimension),
      clusters_(clusters),
      iterations_(iterations),
      seed_(seed) {
    if (dimension == 0 || clusters == 0 || iterations == 0) {
        throw std::invalid_argument("IVF parameters must be positive");
    }
}

void IVFIndex::build(const VectorStorage& storage) {
    if (storage.dimension() != dimension_) {
        throw std::invalid_argument("dimension mismatch");
    }

    auto snapshot = storage.snapshot_with_version();
    auto records = std::move(snapshot.records);
    if (records.empty()) {
        throw std::invalid_argument("cannot build IVF on empty storage");
    }

    // Start with randomly selected input vectors as the centroids.
    const std::size_t cluster_count = std::min(clusters_, records.size());
    std::mt19937 generator(seed_);
    std::shuffle(records.begin(), records.end(), generator);

    centroids_.clear();
    lists_.assign(cluster_count, {});
    for (std::size_t i = 0; i < cluster_count; ++i) {
        centroids_.push_back(records[i].values);
    }

    // Basic Lloyd K-means: assign vectors, then update each centroid.
    for (std::size_t iteration = 0; iteration < iterations_; ++iteration) {
        std::vector<std::vector<double>> sums(
            cluster_count, std::vector<double>(dimension_, 0.0));
        std::vector<std::size_t> counts(cluster_count, 0);

        for (const auto& record : records) {
            std::size_t best_cluster = 0;
            float best_distance = std::numeric_limits<float>::max();

            for (std::size_t cluster = 0; cluster < cluster_count; ++cluster) {
                const float distance = euclidean_distance(
                    record.values, centroids_[cluster]);
                if (distance < best_distance) {
                    best_distance = distance;
                    best_cluster = cluster;
                }
            }

            ++counts[best_cluster];
            for (std::size_t coordinate = 0; coordinate < dimension_; ++coordinate) {
                sums[best_cluster][coordinate] += record.values[coordinate];
            }
        }

        for (std::size_t cluster = 0; cluster < cluster_count; ++cluster) {
            if (counts[cluster] == 0) {
                continue; // Keep the old centroid if a cluster becomes empty.
            }

            for (std::size_t coordinate = 0; coordinate < dimension_; ++coordinate) {
                centroids_[cluster][coordinate] = static_cast<float>(
                    sums[cluster][coordinate] / counts[cluster]);
            }
        }
    }

    // Build the final inverted lists using the updated centroids.
    for (const auto& record : records) {
        std::size_t best_cluster = 0;
        float best_distance = std::numeric_limits<float>::max();

        for (std::size_t cluster = 0; cluster < cluster_count; ++cluster) {
            const float distance = euclidean_distance(
                record.values, centroids_[cluster]);
            if (distance < best_distance) {
                best_distance = distance;
                best_cluster = cluster;
            }
        }
        lists_[best_cluster].push_back(record.id);
    }
    built_version_ = snapshot.version;
}

std::vector<SearchResult> IVFIndex::search(const VectorStorage& storage,
                                           const std::vector<float>& query,
                                           std::size_t k,
                                           std::size_t probes,
                                           Metric metric) const {
    validate_vector(query, dimension_);
    if (centroids_.empty()) {
        throw std::logic_error("IVF index has not been built");
    }
    if (storage.version() != built_version_) {
        throw std::runtime_error("IVF index is stale: rebuild required");
    }
    if (k == 0) {
        return {};
    }

    // Find the closest centroids and search only their inverted lists.
    std::vector<std::pair<float, std::size_t>> centroid_order;
    for (std::size_t i = 0; i < centroids_.size(); ++i) {
        centroid_order.emplace_back(
            euclidean_distance(query, centroids_[i]), i);
    }
    std::sort(centroid_order.begin(), centroid_order.end());
    probes = std::clamp<std::size_t>(probes, 1, centroid_order.size());

    std::vector<SearchResult> results;
    for (std::size_t i = 0; i < probes; ++i) {
        const auto cluster = centroid_order[i].second;
        for (const VectorId id : lists_[cluster]) {
            const auto record = storage.get(id);
            if (record) {
                results.push_back({id, score(query, record->values, metric)});
            }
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



std::size_t IVFIndex::memory_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const auto& centroid : centroids_) bytes += centroid.capacity() * sizeof(float);
    for (const auto& list : lists_) bytes += list.capacity() * sizeof(VectorId);
    return bytes + centroids_.capacity() * sizeof(std::vector<float>) +
           lists_.capacity() * sizeof(std::vector<VectorId>);
}

void IVFIndex::save(const std::filesystem::path& path) const {
    if (centroids_.empty()) throw std::logic_error("cannot save an unbuilt IVF index");
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open IVF output file");
    const std::uint64_t magic = 0x5646495646303031ULL;
    const std::uint64_t dimension = dimension_, count = centroids_.size();
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(&built_version_), sizeof(built_version_));
    for (std::size_t i = 0; i < centroids_.size(); ++i) {
        out.write(reinterpret_cast<const char*>(centroids_[i].data()),
                  static_cast<std::streamsize>(dimension_ * sizeof(float)));
        const std::uint64_t list_size = lists_[i].size();
        out.write(reinterpret_cast<const char*>(&list_size), sizeof(list_size));
        for (const auto id : lists_[i]) out.write(reinterpret_cast<const char*>(&id), sizeof(id));
    }
    if (!out) throw std::runtime_error("failed writing IVF index");
}

void IVFIndex::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open IVF index file");
    std::uint64_t magic = 0, dimension = 0, count = 0, built_version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    in.read(reinterpret_cast<char*>(&built_version), sizeof(built_version));
    if (!in || magic != 0x5646495646303031ULL || dimension != dimension_ ||
        count == 0 || count > clusters_ || count > 1000000) {
        throw std::runtime_error("invalid IVF index file or incompatible parameters");
    }
    std::vector<std::vector<float>> centroids(static_cast<std::size_t>(count),
                                               std::vector<float>(dimension_));
    std::vector<std::vector<VectorId>> lists(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < count; ++i) {
        in.read(reinterpret_cast<char*>(centroids[i].data()),
                static_cast<std::streamsize>(dimension_ * sizeof(float)));
        if (!in) throw std::runtime_error("truncated IVF centroid data");
        for (const float v : centroids[i]) {
            if (!std::isfinite(v)) throw std::runtime_error("non-finite IVF centroid value");
        }
        std::uint64_t list_size = 0;
        in.read(reinterpret_cast<char*>(&list_size), sizeof(list_size));
        if (!in || list_size > 100000000) throw std::runtime_error("invalid IVF list size");
        lists[i].resize(static_cast<std::size_t>(list_size));
        for (auto& id : lists[i]) in.read(reinterpret_cast<char*>(&id), sizeof(id));
        if (!in) throw std::runtime_error("truncated IVF index file");
    }
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("unexpected trailing IVF data");
    centroids_ = std::move(centroids);
    lists_ = std::move(lists);
    built_version_ = built_version;
}

} // namespace vf
