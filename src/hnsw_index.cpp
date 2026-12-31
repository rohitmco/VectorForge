#include "vectorforge/hnsw_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <fstream>
#include <unordered_set>

namespace vf {

HNSWIndex::HNSWIndex(std::size_t dimension,
                     std::size_t M,
                     std::size_t ef_construction,
                     std::uint32_t seed)
    : dimension_(dimension), M_(M), ef_construction_(ef_construction),
      seed_(seed), metric_(Metric::Cosine), max_level_(-1),
      entry_point_(0), built_(false) {
    if (dimension == 0 || M < 2 || ef_construction < M) {
        throw std::invalid_argument("HNSW requires dimension > 0, M >= 2 and ef_construction >= M");
    }
}

std::vector<HNSWIndex::Candidate> HNSWIndex::search_layer(
    const VectorStorage& storage,
    const std::vector<float>& query,
    const std::vector<std::size_t>& entries,
    std::size_t ef,
    int level,
    Metric metric) const {
    // The candidate queue is ordered best-first. The result queue is ordered
    // worst-first so its top is the current distance/score threshold.
    (void)storage; // Nodes keep their vector values for fast index traversal.
    using QueueItem = Candidate;
    std::priority_queue<QueueItem> candidates;
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> best;
    // Flat visited bitset avoids per-call hash-node heap allocations.
    std::vector<std::uint8_t> visited(nodes_.size(), 0);

    for (const auto entry : entries) {
        if (entry >= nodes_.size() || nodes_[entry].level < level || visited[entry]) continue;
        visited[entry] = 1;
        const float value = score(query, nodes_[entry].values, metric);
        candidates.push({value, entry});
        best.push({value, entry});
    }

    // Standard HNSW termination: stop when candidates are exhausted or the best
    // remaining candidate is worse than the worst element in the ef-sized result set.
    while (!candidates.empty()) {
        const auto current = candidates.top();
        candidates.pop();
        if (best.size() >= ef && current.first < best.top().first) break;

        for (const auto neighbour : nodes_[current.second].links[level]) {
            if (visited[neighbour]) continue;
            visited[neighbour] = 1;
            const float value = score(query, nodes_[neighbour].values, metric);
            if (best.size() < ef || value > best.top().first) {
                candidates.push({value, neighbour});
                best.push({value, neighbour});
                if (best.size() > ef) best.pop();
            }
        }
    }

    std::vector<Candidate> result;
    result.reserve(best.size());
    while (!best.empty()) {
        result.push_back(best.top());
        best.pop();
    }
    std::sort(result.begin(), result.end(),
              [](const Candidate& a, const Candidate& b) { return a.first > b.first; });
    return result;
}

void HNSWIndex::prune_neighbours(const VectorStorage& storage,
                                 std::size_t node_index,
                                 int level,
                                 Metric metric) {
    (void)storage;
    auto& links = nodes_[node_index].links[level];
    const std::size_t cap = level == 0 ? 2 * M_ : M_;
    if (links.size() <= cap) return;

    const auto& center = nodes_[node_index].values;
    std::vector<Candidate> ranked;
    ranked.reserve(links.size());
    for (const auto n : links) {
        if (n == node_index || n >= nodes_.size()) continue;
        ranked.push_back({score(center, nodes_[n].values, metric), n});
    }

    // Sort descending by score (higher is better for all supported metrics).
    std::sort(ranked.rbegin(), ranked.rend());
    links.clear();

    std::vector<std::size_t> discarded;
    discarded.reserve(ranked.size());
    for (const auto& [s, n] : ranked) {
        if (links.size() >= cap) break;
        if (std::find(links.begin(), links.end(), n) != links.end()) continue;

        bool diverse = true;
        for (const auto kept : links) {
            if (score(nodes_[n].values, nodes_[kept].values, metric) > s) {
                diverse = false;
                break;
            }
        }

        if (diverse) {
            links.push_back(n);
        } else {
            discarded.push_back(n);
        }
    }
    // Keep closest pruned connections if diversity filtering left fewer than cap.
    for (const auto n : discarded) {
        if (links.size() >= cap) break;
        links.push_back(n);
    }
}

void HNSWIndex::build(const VectorStorage& storage, Metric metric) {
    if (storage.dimension() != dimension_) throw std::invalid_argument("dimension mismatch");
    auto snapshot = storage.snapshot_with_version();
    auto records = std::move(snapshot.records);
    if (records.empty()) throw std::invalid_argument("cannot build HNSW on empty storage");

    nodes_.clear();
    max_level_ = -1;
    entry_point_ = 0;
    metric_ = metric;
    built_ = false;

    std::mt19937 generator(seed_);
    std::shuffle(records.begin(), records.end(), generator);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double level_multiplier = 1.0 / std::log(static_cast<double>(M_));

    for (const auto& record : records) {
        int level = static_cast<int>(-std::log(std::max(uniform(generator), 1e-12)) * level_multiplier);
        level = std::min(level, 16); // Prevent an extreme random level.
        const std::size_t new_index = nodes_.size();
        nodes_.push_back(Node{record.id, record.values, level,
                              std::vector<std::vector<std::size_t>>(static_cast<std::size_t>(level + 1))});

        if (max_level_ < 0) {
            max_level_ = level;
            entry_point_ = new_index;
            continue;
        }

        const auto query_record = record.values;
        std::size_t current_entry = entry_point_;
        // Greedy descent through levels above the new node's level.
        for (int current_level = max_level_; current_level > level; --current_level) {
            bool changed = true;
            while (changed) {
                changed = false;
                float best_score = score(query_record, nodes_[current_entry].values, metric_);
                for (const auto neighbour : nodes_[current_entry].links[current_level]) {
                    const float candidate_score = score(query_record, nodes_[neighbour].values, metric_);
                    if (candidate_score > best_score) {
                        best_score = candidate_score;
                        current_entry = neighbour;
                        changed = true;
                    }
                }
            }
        }

        const int connect_top = std::min(level, max_level_);
        for (int current_level = connect_top; current_level >= 0; --current_level) {
            const auto nearest = search_layer(storage, query_record, {current_entry},
                                              ef_construction_, current_level, metric_);
            auto& new_links = nodes_[new_index].links[current_level];
            for (const auto& [cand_score, neighbour] : nearest) {
                (void)cand_score;
                if (neighbour != new_index) {
                    new_links.push_back(neighbour);
                }
            }
            prune_neighbours(storage, new_index, current_level, metric_);
            for (const auto neighbour : new_links) {
                auto& rev_links = nodes_[neighbour].links[current_level];
                if (std::find(rev_links.begin(), rev_links.end(), new_index) == rev_links.end()) {
                    rev_links.push_back(new_index);
                    prune_neighbours(storage, neighbour, current_level, metric_);
                }
            }
            if (!nearest.empty()) current_entry = nearest.front().second;
        }

        if (level > max_level_) {
            max_level_ = level;
            entry_point_ = new_index;
        }
    }
    built_ = true;
    built_version_ = snapshot.version;
}

std::vector<SearchResult> HNSWIndex::search(const VectorStorage& storage,
                                            const std::vector<float>& query,
                                            std::size_t k,
                                            std::size_t ef_search,
                                            Metric metric) const {
    validate_vector(query, dimension_);
    if (!built_) throw std::logic_error("HNSW index has not been built");
    if (storage.version() != built_version_) {
        throw std::runtime_error(
            "HNSW index is stale: rebuild required (storage v" +
            std::to_string(storage.version()) + ", index v" +
            std::to_string(built_version_) + ")");
    }
    if (metric != metric_) {
        throw std::invalid_argument("HNSW search metric must match build metric");
    }
    if (k == 0 || nodes_.empty()) return {};
    if (storage.dimension() != dimension_) throw std::invalid_argument("dimension mismatch");

    std::size_t current_entry = entry_point_;
    for (int level = max_level_; level > 0; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            float best_score = score(query, nodes_[current_entry].values, metric);
            for (const auto neighbour : nodes_[current_entry].links[level]) {
                const float candidate_score = score(query, nodes_[neighbour].values, metric);
                if (candidate_score > best_score) {
                    best_score = candidate_score;
                    current_entry = neighbour;
                    changed = true;
                }
            }
        }
    }

    const auto candidates = search_layer(storage, query, {current_entry},
                                         std::max(ef_search, k), 0, metric);
    std::vector<SearchResult> results;
    results.reserve(std::min(k, candidates.size()));
    for (std::size_t i = 0; i < candidates.size() && results.size() < k; ++i) {
        const auto id = nodes_[candidates[i].second].id;
        if (storage.get(id)) results.push_back({id, candidates[i].first});
    }
    return results;
}



std::size_t HNSWIndex::memory_bytes() const noexcept {
    std::size_t bytes = nodes_.capacity() * sizeof(Node);
    for (const auto& node : nodes_) {
        bytes += node.values.capacity() * sizeof(float);
        bytes += node.links.capacity() * sizeof(std::vector<std::size_t>);
        for (const auto& layer : node.links) bytes += layer.capacity() * sizeof(std::size_t);
    }
    return bytes;
}

void HNSWIndex::save(const std::filesystem::path& path) const {
    if (!built_) throw std::logic_error("cannot save an unbuilt HNSW index");
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open HNSW output file");
    const std::uint64_t magic = 0x5646484e53573031ULL;
    const std::uint64_t dimension = dimension_, M = M_, ef = ef_construction_;
    const std::uint64_t count = nodes_.size(), entry = entry_point_;
    const std::int32_t maximum = max_level_;
    const std::uint8_t metric = static_cast<std::uint8_t>(metric_);
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
    out.write(reinterpret_cast<const char*>(&M), sizeof(M));
    out.write(reinterpret_cast<const char*>(&ef), sizeof(ef));
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
    out.write(reinterpret_cast<const char*>(&maximum), sizeof(maximum));
    out.write(reinterpret_cast<const char*>(&metric), sizeof(metric));
    out.write(reinterpret_cast<const char*>(&built_version_), sizeof(built_version_));
    for (const auto& node : nodes_) {
        out.write(reinterpret_cast<const char*>(&node.id), sizeof(node.id));
        out.write(reinterpret_cast<const char*>(node.values.data()),
                  static_cast<std::streamsize>(dimension_ * sizeof(float)));
        const std::int32_t level = node.level;
        out.write(reinterpret_cast<const char*>(&level), sizeof(level));
        for (const auto& layer : node.links) {
            const std::uint64_t links = layer.size();
            out.write(reinterpret_cast<const char*>(&links), sizeof(links));
            for (const auto neighbour : layer) {
                const std::uint64_t value = neighbour;
                out.write(reinterpret_cast<const char*>(&value), sizeof(value));
            }
        }
    }
    if (!out) throw std::runtime_error("failed writing HNSW index");
}

void HNSWIndex::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open HNSW index file");
    std::uint64_t magic = 0, dimension = 0, M = 0, ef = 0, count = 0, entry = 0;
    std::int32_t maximum = -1;
    std::uint8_t metric = 0;
    std::uint64_t built_version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
    in.read(reinterpret_cast<char*>(&M), sizeof(M));
    in.read(reinterpret_cast<char*>(&ef), sizeof(ef));
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    in.read(reinterpret_cast<char*>(&entry), sizeof(entry));
    in.read(reinterpret_cast<char*>(&maximum), sizeof(maximum));
    in.read(reinterpret_cast<char*>(&metric), sizeof(metric));
    in.read(reinterpret_cast<char*>(&built_version), sizeof(built_version));
    if (!in || magic != 0x5646484e53573031ULL || dimension != dimension_ ||
        M != M_ || ef != ef_construction_ || count == 0 || count > 100000000 ||
        maximum < 0 || maximum > 16 || entry >= count || metric > 2) {
        throw std::runtime_error("invalid HNSW index file or incompatible parameters");
    }
    std::vector<Node> loaded;
    loaded.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        Node node;
        std::int32_t level = -1;
        in.read(reinterpret_cast<char*>(&node.id), sizeof(node.id));
        node.values.resize(dimension_);
        in.read(reinterpret_cast<char*>(node.values.data()),
                static_cast<std::streamsize>(dimension_ * sizeof(float)));
        if (!in) throw std::runtime_error("truncated HNSW node data");
        for (const float v : node.values) {
            if (!std::isfinite(v)) throw std::runtime_error("non-finite HNSW node value");
        }
        in.read(reinterpret_cast<char*>(&level), sizeof(level));
        if (!in || level < 0 || level > maximum) throw std::runtime_error("invalid HNSW node");
        node.level = level;
        node.links.resize(static_cast<std::size_t>(level + 1));
        for (auto& layer : node.links) {
            std::uint64_t links = 0;
            in.read(reinterpret_cast<char*>(&links), sizeof(links));
            if (!in || links > count) throw std::runtime_error("invalid HNSW link count");
            layer.resize(static_cast<std::size_t>(links));
            for (auto& neighbour : layer) {
                std::uint64_t value = 0;
                in.read(reinterpret_cast<char*>(&value), sizeof(value));
                if (!in || value >= count) throw std::runtime_error("invalid HNSW neighbour");
                neighbour = static_cast<std::size_t>(value);
            }
        }
        loaded.push_back(std::move(node));
    }
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("unexpected trailing HNSW data");
    if (loaded[static_cast<std::size_t>(entry)].level != maximum) {
        throw std::runtime_error("invalid HNSW entry point level");
    }
    for (const auto& node : loaded) {
        for (std::size_t layer = 0; layer < node.links.size(); ++layer) {
            for (const auto neighbour : node.links[layer]) {
                if (loaded[neighbour].level < static_cast<int>(layer)) {
                    throw std::runtime_error("HNSW edge points to a node missing that layer");
                }
            }
        }
    }
    nodes_ = std::move(loaded);
    entry_point_ = static_cast<std::size_t>(entry);
    max_level_ = maximum;
    metric_ = static_cast<Metric>(metric);
    built_version_ = built_version;
    built_ = true;
}

} // namespace vf
