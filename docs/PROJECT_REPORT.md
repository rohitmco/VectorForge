# VectorForge — Building a Vector Search Engine from Scratch

**Student Name:** Maddu Rohit  
**Roll Number:** 25115087  
**Department:** Electrical Engineering  
**Institution:** Indian Institute of Technology Roorkee (IIT Roorkee)  
**Chapter:** ACM Student Chapter, IIT Roorkee  
**Project:** VectorForge — Building a Vector Search Engine from Scratch  

---

## Abstract

VectorForge is a C++20 vector search engine built from scratch without external approximate nearest-neighbour (ANN) libraries such as FAISS, hnswlib, or Annoy. It implements fixed-dimensional vector storage, three similarity/distance metrics (cosine similarity, dot product, and Euclidean distance), exact brute-force Top-K search, and three ANN indexing algorithms: Inverted File (IVF) with K-means clustering, multilayer Hierarchical Navigable Small World (HNSW) graphs, and random-hyperplane Locality-Sensitive Hashing (LSH). The project also provides binary persistence for collections and indexes, a command-line interface (`vf_cli`), a native benchmark suite (`vf_benchmark`) with Python plotting (`run_benchmarks.py`), and a small feature-hashed document retrieval demonstration (`application/semantic_search.py`).

---

## 1. Introduction

Nearest-neighbour search over high-dimensional vectors is a core building block in modern information retrieval, recommendation systems, and similarity search. While exact brute-force search guarantees 100% recall, its $O(ND)$ query complexity becomes expensive as the dataset size $N$ grows. Approximate nearest-neighbour (ANN) algorithms trade a controlled amount of recall for sub-linear query latency, at the cost of index construction time and additional memory. VectorForge was built to implement, test, and benchmark these trade-offs directly in C++20.

---

## 2. Problem Statement

Given a collection of $N$ fixed-dimensional vectors in $\mathbb{R}^D$ with unique 64-bit identifiers and a query vector $q \in \mathbb{R}^D$, return the $K$ most similar vectors according to a chosen metric (cosine similarity, dot product, or Euclidean distance), supporting:
1. Fast exact ground-truth Top-K search.
2. Approximate Top-K search using IVF, HNSW, and LSH.
3. Safe persistence (save/load) of vector collections and built ANN indexes.
4. Reproducible measurement of build time, average and p95 query latency, Recall@10, and index memory usage.

---

## 3. Project Objectives

1. Implement thread-safe, fixed-dimensional `VectorStorage` with validation, single/bulk insertion, lookup, deletion, and snapshots.
2. Implement cosine similarity, dot product, and Euclidean distance with a unified descending score convention.
3. Implement exact brute-force Top-K search as the ground-truth baseline.
4. Implement IVF (K-means), multilayer HNSW, and random-hyperplane LSH from scratch.
5. Support binary save/load for collections and all three ANN index structures.
6. Provide a C++ CLI (`vf_cli`), C++ library demo (`vectorforge_demo`), and a Python document retrieval example (`application/semantic_search.py`).
7. Verify correctness with automated C++ tests (`vectorforge_tests`) and benchmark performance across 1k, 10k and 100k datasets at 128D, plus 1k and 10k datasets at 256D; a separate 10k HNSW efSearch sweep evaluates the recall/latency trade-off.

---

## 4. System Architecture

The repository is organized into modular components:
- `include/vectorforge/`: Public C++20 headers (`vector.hpp`, `storage.hpp`, `metrics.hpp`, `exact_search.hpp`, `ivf_index.hpp`, `hnsw_index.hpp`, `lsh_index.hpp`, `persistence.hpp`, `vectorforge.hpp`).
- `src/`: Core library implementations and `cli.cpp` (`vf_cli`).
- `tests/test_core.cpp`: Automated correctness, edge-case, and persistence tests.
- `examples/demo.cpp`: Minimal C++ library usage example (`vectorforge_demo`).
- `benchmarks/`: Native benchmark (`benchmark.cpp`) and Python runner/plotter (`run_benchmarks.py`).
- `application/`: Feature-hashed document retrieval demo (`semantic_search.py`) and sample text files.
- `docs/`: Assignment checklist, benchmark protocol, demo script, and this report.

---

## 5. Technologies Used

- **Language & Standard:** C++20 (`CMAKE_CXX_STANDARD 20`, `-Wall -Wextra -Wpedantic`)
- **Build & Test:** CMake 3.20+, CTest
- **Compiler:** AppleClang (macOS)
- **Scripting & Visualization:** Python 3, `numpy`, `matplotlib`

---

## 6. Vector Storage Implementation

`VectorStorage` (`include/vectorforge/storage.hpp`, `src/storage.cpp`) stores `VectorRecord` entries (`uint64_t id` and `std::vector<float> values`) in an `std::unordered_map<VectorId, VectorRecord>` guarded by `std::shared_mutex` for concurrent reads and exclusive writes.
- `validate_vector()` rejects empty vectors, dimension mismatches, and non-finite values (`NaN`, `+\infty`, `-\infty`) via `std::isfinite`.
- `insert()` rejects duplicate IDs.
- `bulk_insert()` validates the entire batch (dimensions, finite values, and duplicate IDs both within the batch and against existing storage) before mutating the map, ensuring atomic all-or-nothing insertion.
- `get()` returns `std::optional<VectorRecord>` by value so callers never hold dangling references after lock release.
- `erase()` removes a vector by ID and increments the collection version. ANN indexes reject searches against a changed collection as stale and require a rebuild; they do not silently continue against modified storage.

---

## 7. Distance Metrics

Implemented in `src/metrics.cpp`:
- **Cosine Similarity:** $\frac{q \cdot x}{\|q\|_2 \|x\|_2}$ (returns `0.0f` if either norm is zero).
- **Dot Product:** $\sum_{i=0}^{D-1} q_i x_i$.
- **Euclidean Distance:** $\sqrt{\sum_{i=0}^{D-1} (q_i - x_i)^2}$.

To allow a single descending-order ranking across all indexes, `score()` negates Euclidean distance so that **higher scores always indicate closer/better matches**.

---

## 8. Exact Brute-Force Search

`brute_force_search()` (`src/exact_search.cpp`) takes a `snapshot()` of `VectorStorage`, scores every vector against the query using `score()`, and uses `std::partial_sort` to return the Top-K results in $O(ND + N \log K)$ time. It serves as the ground-truth baseline for Recall@10.

---

## 9. IVF Implementation

`IVFIndex` (`src/ivf_index.cpp`) partitions vectors into $C$ clusters using Lloyd's K-means:
1. Shuffles records with a fixed seed and selects $C$ initial centroids.
2. Assigns each vector to its nearest centroid (by Euclidean distance) and recomputes cluster means for `iterations` rounds.
3. Builds inverted lists mapping each cluster ID to its assigned `VectorId`s.

At query time, `search()` ranks all $C$ centroids, probes the top `nprobe` clusters, retrieves candidate records from storage and returns the Top-K results. A version check rejects a collection changed since the index was built.

---

## 10. HNSW Implementation

`HNSWIndex` (`src/hnsw_index.cpp`) implements a multilayer navigable small-world graph:
- Each node is assigned a random maximum level $l = \lfloor -\ln(u) / \ln(M) \rfloor$ (capped at 16) and stores a copy of its vector values for cache-friendly traversal.
- Insertion greedily descends from `max_level_` to `level + 1`, then runs `search_layer` with `ef_construction` at each layer down to `0`, connecting up to $2M$ neighbours at level `0` and $M$ neighbours at higher layers.
- `prune_neighbours()` enforces capacity ($2M$ at level 0, $M$ above) using the HNSW diversity heuristic: a candidate neighbour is skipped if it is closer to an already-selected neighbour than to the center node.
- `search_layer()` uses a flat `std::vector<std::uint8_t>` visited array (avoiding per-call `unordered_set` heap allocations) and terminates when candidates are exhausted or the best remaining candidate is worse than the worst element in the `ef`-sized result queue.
- `search()` enforces metric consistency (`metric == metric_`) and skips deleted vectors while collecting up to $K$ valid results.

---

## 11. Random-Hyperplane LSH

`LSHIndex` (`src/lsh_index.cpp`) constructs `num_tables` hash tables, each with `num_bits` random Gaussian hyperplanes. Each vector is hashed to a `uint64_t` signature where bit $b$ is `1` if the dot product with hyperplane $b$ is $\ge 0$. At query time, matching buckets across all tables are unioned, deduplicated, retrieved from storage and ranked by exact `score()`. A version check rejects a collection changed since the index was built.

---

## 12. Binary Persistence

`src/persistence.cpp` and each index's `save()`/`load()` methods serialize collections and indexes to native binary files with magic headers (`0x5646484e53573031ULL` for HNSW, etc.), dimensions, parameters, counts, and bounds checks on load. Corrupted headers, truncated files, or incompatible parameters throw `std::runtime_error`.

---

## 13. CLI Implementation

`vf_cli` (`src/cli.cpp`) provides commands for `import` (CSV with `\r\n` stripping), `info`, `query` (exact), `ivf-build`/`ivf-query`, `hnsw-build`/`hnsw-query` (with optional build metric), and `lsh-build`/`lsh-query`. Numeric parsing uses `std::from_chars` and `std::stof` with full-string consumption and `std::isfinite` checks, rejecting malformed tokens (`1abc`), negative IDs (`-1`), `nan`, `inf`, and zero/empty parameters.

---

## 14. Python Semantic-Search Application

`application/semantic_search.py` demonstrates document retrieval over `application/documents/*.txt`. It hashes each word deterministically into a 256-dimensional float vector (feature hashing) and ranks documents by cosine similarity. **Note:** This is a lightweight feature-hashing demonstration, not a trained neural/semantic embedding model.

---

## 15. Testing and Validation

`tests/test_core.cpp` (`vectorforge_tests`, with `CHECK` macros active even in Release builds) verifies:
- Metric calculations (`dot_product`, `euclidean_distance`, `cosine_similarity`) and dimension mismatch errors.
- Atomic `bulk_insert`, duplicate ID rejection, `NaN`/`±inf` rejection, and `erase()`.
- Exact, IVF, HNSW, and LSH search and binary `save()`/`load()` round-trips.
- HNSW metric mismatch rejection, deleted-vector handling (returning $K$ valid non-deleted results), and `efSearch` recall scaling.

---

## 16. Benchmark Methodology

`benchmarks/benchmark.cpp` (`vf_benchmark`) generates $N$ Gaussian random vectors in $\mathbb{R}^D$ and 20 query vectors using a fixed seed (`42`), builds `VectorStorage`, `IVFIndex`, `HNSWIndex`, and `LSHIndex`, and measures build time, average query latency, p95 query latency, Recall@10 against exact cosine Top-10, and estimated index-owned buffer bytes (`*_index_bytes`, distinct from process RSS).

---

### Recorded benchmark environment

The development environment recorded for these experiments was macOS on a machine with hostname `Ms-MacBook-Air`, using AppleClang from `/usr/bin/c++` (exact compiler version not captured), C++20 and a CMake `Release` build. The exact MacBook Air model/CPU, macOS release and CMake version were not recorded. The exact source revision used for each historical benchmark series was also not consistently preserved; a CSV's commit/merge date is not evidence of the source revision used to generate it. These missing values are disclosed rather than guessed. See `docs/BENCHMARK_PROTOCOL.md` for the reproducibility requirements.

## 17. Committed Benchmark Evidence

The repository contains two distinct benchmark series. The original series
has three repetitions for 1,000 and 10,000 vectors at both 128D and 256D.
The scaling series has three repetitions for 1,000, 10,000 and 100,000
vectors at 128D. Each uses 20 queries and HNSW efSearch=64. Do not combine
values across the two series: they are separate benchmark executions and
their measured timings differ. The committed files are:

- Aggregated measurements: `benchmarks/results.csv`
- Twelve raw run files for the 1k/10k configurations:
  `benchmarks/raw_n{1000,10000}_d{128,256}_r{1,2,3}.csv`
- Scaling-series aggregate: `benchmarks/scaling/results.csv`
- Nine scaling raw runs: `benchmarks/scaling/raw_n{1000,10000,100000}_d128_r{1,2,3}.csv`
- Scaling plots: `benchmarks/scaling/latency_comparison.png` and
  `benchmarks/scaling/recall.png`
- 10k HNSW efSearch sweep: `benchmarks/sweeps/hnsw_ef_10k.csv`
- Earlier standalone 100k run (separate from scaling series):
  `benchmarks/raw_n100000_d128_r1.csv`
- Latency plots: `benchmarks/latency_comparison.png`,
  `benchmarks/latency_comparison_d128.png`,
  `benchmarks/latency_comparison_d256.png`
- Recall plots: `benchmarks/recall.png`, `benchmarks/recall_d128.png`,
  `benchmarks/recall_d256.png`

The table below reports mean query latency (ms) and Recall@10 from the
three-run aggregate. Exact search is the ground-truth baseline.

| Dataset | Exact avg | IVF avg | HNSW avg | LSH avg | IVF recall | HNSW recall | LSH recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1k × 128D | 0.143 | 0.071 | 0.114 | 0.045 | 0.505 | 0.985 | 0.170 |
| 10k × 128D | 1.493 | 0.791 | 0.254 | 0.271 | 0.445 | 0.550 | 0.245 |
| 1k × 256D | 0.289 | 0.194 | 0.221 | 0.083 | 0.650 | 0.965 | 0.145 |
| 10k × 256D | 3.037 | 1.509 | 0.483 | 0.381 | 0.510 | 0.465 | 0.150 |

All four configurations use 20 queries per run and HNSW efSearch=64. The
aggregated CSV also records p95 query latency, build times, and estimated
index-owned memory. The raw files preserve the individual repetitions so the
aggregates can be independently checked. These are machine-specific timings;
do not generalize them to other hardware or compilers.

The scaling-series 100,000 × 128D three-run aggregate records average query
latencies of 19.841 ms (exact), 11.018 ms (IVF), 0.827 ms (HNSW), and
3.021 ms (LSH), with Recall@10 of 1.000, 0.400, 0.225, and 0.235,
respectively. Its source is `benchmarks/scaling/results.csv`; the three
individual repetitions are committed alongside it. A separate earlier
standalone 100k run in `benchmarks/raw_n100000_d128_r1.csv` records
different timings (19.6583/11.3601/0.708719/3.22444 ms) and is not part of
the scaling aggregate. Keep these two experiments distinct.

### Parameter sweeps

Scope: 10,000 vectors, 128 dimensions, 100 queries. Parameter sweeps at 100,000 vectors were skipped because of build time. Data: `benchmarks/sweeps/`.

**HNSW**

| M | efConstruction | efSearch | recall_at_10 | avg_ms | p95_ms | build_ms | index_bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 100 | 64 | 0.463 | 0.162 | 0.214 | 4807 | 7815560 |
| 8 | 100 | 128 | 0.647 | 0.261 | 0.290 | 4807 | 7815560 |
| 8 | 100 | 256 | 0.823 | 0.465 | 0.505 | 4807 | 7815560 |
| 8 | 100 | 512 | 0.936 | 0.799 | 0.876 | 4807 | 7815560 |
| 8 | 200 | 64 | 0.468 | 0.152 | 0.181 | 5978 | 7815560 |
| 8 | 200 | 128 | 0.646 | 0.262 | 0.292 | 5978 | 7815560 |
| 8 | 200 | 256 | 0.830 | 0.709 | 1.124 | 5978 | 7815560 |
| 8 | 200 | 512 | 0.954 | 0.813 | 0.913 | 5978 | 7815560 |
| 12 | 100 | 64 | 0.588 | 0.208 | 0.264 | 10246 | 8446080 |
| 12 | 100 | 128 | 0.806 | 0.353 | 0.397 | 10246 | 8446080 |
| 12 | 100 | 256 | 0.950 | 0.605 | 0.669 | 10246 | 8446080 |
| 12 | 100 | 512 | 0.989 | 0.970 | 1.056 | 10246 | 8446080 |
| 12 | 200 | 64 | 0.586 | 0.198 | 0.232 | 11607 | 8446080 |
| 12 | 200 | 128 | 0.808 | 0.341 | 0.369 | 11607 | 8446080 |
| 12 | 200 | 256 | 0.937 | 0.589 | 0.620 | 11607 | 8446080 |
| 12 | 200 | 512 | 0.992 | 0.962 | 0.995 | 11607 | 8446080 |
| 24 | 100 | 64 | 0.833 | 0.350 | 0.458 | 46784 | 10342600 |
| 24 | 100 | 128 | 0.966 | 0.558 | 0.647 | 46784 | 10342600 |
| 24 | 100 | 256 | 0.998 | 0.875 | 0.949 | 46784 | 10342600 |
| 24 | 100 | 512 | 1.000 | 1.307 | 1.690 | 46784 | 10342600 |
| 24 | 200 | 64 | 0.835 | 0.353 | 0.473 | 53058 | 10342600 |
| 24 | 200 | 128 | 0.954 | 0.561 | 0.627 | 53058 | 10342600 |
| 24 | 200 | 256 | 0.993 | 0.885 | 0.963 | 53058 | 10342600 |
| 24 | 200 | 512 | 1.000 | 1.274 | 1.594 | 53058 | 10342600 |

**IVF**

| clusters | nprobe | recall_at_10 | avg_ms | p95_ms | build_ms | index_bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 0.093 | 0.069 | 0.088 | 1641 | 144368 |
| 64 | 4 | 0.269 | 0.218 | 0.256 | 1641 | 144368 |
| 64 | 8 | 0.408 | 0.412 | 0.477 | 1641 | 144368 |
| 64 | 16 | 0.629 | 0.951 | 0.991 | 1641 | 144368 |
| 64 | 32 | 0.855 | 1.745 | 2.214 | 1641 | 144368 |
| 64 | 64 | 1.000 | 3.191 | 4.163 | 1641 | 144368 |

**LSH**

| tables | bits | recall_at_10 | avg_ms | p95_ms | build_ms | index_bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 0.057 | 0.070 | 0.093 | 82 | 511744 |
| 4 | 12 | 0.008 | 0.016 | 0.020 | 115 | 977368 |
| 8 | 8 | 0.121 | 0.122 | 0.150 | 146 | 1022720 |
| 8 | 12 | 0.012 | 0.032 | 0.040 | 231 | 1951656 |
| 16 | 8 | 0.213 | 0.243 | 0.277 | 295 | 2049920 |
| 16 | 12 | 0.028 | 0.067 | 0.077 | 463 | 3898360 |
| 32 | 8 | 0.394 | 0.471 | 0.539 | 599 | 4096192 |
| 32 | 12 | 0.061 | 0.129 | 0.140 | 941 | 7809400 |

![Recall vs latency](../benchmarks/sweeps/sweep_recall_vs_latency_10k.png)

![Recall vs memory](../benchmarks/sweeps/sweep_recall_vs_memory_10k.png)

## 18. Algorithm Comparison

At 10k × 128D, HNSW has the lowest measured average query latency among the
four methods (0.254 ms), while its Recall@10 is 0.550. At 10k × 256D, LSH
has the lowest average latency (0.381 ms), with Recall@10 of 0.150; HNSW
records 0.483 ms and Recall@10 of 0.465. At 1k, HNSW recall is high
(0.985 at 128D and 0.965 at 256D), while its query latency is not always
lower than exact search. The results demonstrate that performance depends on
dataset size, dimensionality, index parameters, and recall requirements.
They should be interpreted as measurements of these generated Gaussian
datasets, not universal rankings.

`benchmarks/results.csv` is the source of the reported aggregate values.

## 19. Technical Challenges and Solutions

1. **HNSW Level-0 Pruning & Deletion Bugs:** Level 0 was initially pruned to $M$ instead of $2M$, and deleted candidates could leave fewer than $K$ results. Fixed `prune_neighbours` to use `2 * M_` at level 0 with diversity filtering and updated `search` to continue scanning candidates until $K$ valid results are found.
2. **HNSW Metric Consistency:** Queries could silently use a different metric than the build metric; enforced `metric == metric_` in `HNSWIndex::search`.
3. **Strict CLI Parsing & CRLF:** `std::stoull("-1")` wrapped around and `1abc` was partially parsed; replaced with `std::from_chars`, `std::stof` full-string checks, `std::isfinite`, and `\r` stripping.

---

## 20. Learning Outcomes

Implementing VectorForge connected approximate-nearest-neighbour algorithms with the engineering requirements of a dependable C++ system. Exact search provided a ground-truth baseline for IVF, HNSW and LSH, while the parameter sweeps made recall, query latency, build cost and index memory trade-offs measurable. The experiments also showed that performance depends on dataset distribution and parameter choices: HNSW performed strongly on some smaller configurations, but its recall at fixed `efSearch` was substantially lower on the 100k Gaussian dataset.

The correctness work highlighted that plausible search results are not enough. Input validation, collection mutation tracking, stale-index rejection and persistence round-trip tests are necessary to prevent subtle errors after data changes or reloads. Keeping raw benchmark runs, aggregates and protocol details together also makes performance claims easier to reproduce and audit.

The implementation has limitations: native binary formats are platform-specific and do not include a collection checksum, so persisted indexes must be paired with the collection used to build them. The text retrieval example uses feature hashing rather than learned semantic embeddings. A future iteration would prioritise collection identity in persisted indexes, portable versioned formats and broader tests across data distributions.

## 21. Limitations and Future Improvements

- IVF uses random initial centroids; K-means++ would improve cluster quality.
- Benchmark timings vary between separate executions even on nominally identical configurations; the original and scaling series are reported separately. The scaling series includes three 100k × 128D repetitions.
- Binary persistence uses native host endianness without collection checksums.
- `application/semantic_search.py` uses feature hashing rather than a learned embedding model.

---

## 22. Engineering Reflection

The most important lesson from this project was that implementing an algorithm is only one part of building a reliable system. The work on HNSW pruning and search behaviour, validation of malformed inputs, stale-index detection and persistence tests showed how edge cases can undermine an otherwise convincing demonstration. Benchmarking also changed how I evaluate an ANN method: query speed alone is not meaningful without recall, build time, memory use and a clearly described dataset. If I extend the project, I would first improve persisted collection identity and portability, then evaluate the indexes on additional real-world data distributions.

The section is written as an engineering reflection on the documented implementation and experiments; it does not claim unrecorded personal experiences.

## 23. AI Assistance Disclosure

AI tools, including ChatGPT and coding agents, were used during development to assist with debugging, code review, implementation fixes and documentation. The submitted implementation should be reviewed and understood by the student, who remains responsible for its correctness and for complying with the assignment's rules on permitted assistance. This statement records the assistance used; it does not claim that an organiser has approved it.

## 24. Conclusion

VectorForge successfully implements exact search, IVF, multilayer HNSW, and LSH in C++20 with binary persistence, a CLI, automated tests, and reproducible benchmarks, fulfilling the technical objectives of the assignment.
