# VectorForge — design notes

## 1. Project goal

VectorForge is a small C++20 vector search engine. It demonstrates how vectors can be stored, compared and searched with exact and approximate methods. The implementation avoids external vector-indexing libraries so the data structures and search procedures remain visible.

## 2. Vector storage

A record contains a 64-bit ID and a `std::vector<float>`. One storage object has a fixed dimension. `VectorStorage` uses an unordered map for ID lookup and a shared mutex for safe access to the collection. `get()` returns a copy rather than a pointer whose lifetime could outlive the lock. Bulk insertion validates the complete batch before changing the collection, preventing partial insertion on a bad row.

A built ANN index is a snapshot of the collection. After changing the collection, rebuild its index. Search methods also check whether candidate IDs still exist in the supplied storage.

## 3. Similarity functions

The implementation supports:

- Dot product: `sum(q[i] * x[i])`.
- Euclidean distance: `sqrt(sum((q[i] - x[i])^2))`.
- Cosine similarity: dot product divided by the product of vector lengths.

All results are sorted in descending score order. Euclidean distance is negated so that a higher score always means a better match. Cosine similarity for a zero vector is defined as zero to avoid division by zero.

## 4. Exact search

Exact search takes a snapshot of the collection, calculates the selected score for every vector, and uses `partial_sort` to keep the best K results.

- Scoring: `O(ND)`.
- Selection: approximately `O(N log K)`.
- Temporary result storage: `O(N)`.

Exact search is the ground-truth baseline for the recall experiments.

## 5. IVF and K-means

IVF groups vectors into clusters using Lloyd's K-means algorithm:

1. Shuffle the records with a fixed seed and select initial centroids from the data.
2. Assign each vector to the closest centroid using Euclidean distance.
3. Calculate a new mean for each non-empty cluster.
4. Repeat for the configured number of iterations.
5. Build inverted lists containing the IDs assigned to each cluster.

At query time, the query is compared with all centroids. The closest `nprobe` clusters are searched, and candidates are ranked using the selected metric. The index is approximate because relevant vectors can be in clusters that were not probed.

Approximate build cost is `O(I * N * C * D)`, where I is the number of K-means iterations and C is the cluster count. Query cost includes `O(CD)` centroid comparisons plus scoring the vectors in the selected lists.

## 6. HNSW

The graph implementation is a multilayer Hierarchical Navigable Small World index.

- Each vector becomes a node.
- A random level is sampled using an exponentially decaying distribution based on M.
- A node has links on every layer from zero through its assigned level.
- Insertion starts at the current entry point and greedily descends through layers above the new node's level.
- At each eligible layer, `search_layer` finds nearby existing nodes using an `efConstruction` candidate/result queue.
- The new node connects to selected neighbours. Reverse links are added and pruned to limit node degree.
- Query search greedily descends from the top layer, then runs a wider best-first search at layer zero using `efSearch`.

To keep construction predictable on large datasets, the implementation also applies a visit budget proportional to the requested `ef` value. This is an engineering trade-off: it limits worst-case work but can lower recall. Increasing M, efConstruction and efSearch can improve graph quality at the cost of build time, memory and query time.

HNSW nodes keep a copy of their vector values. This avoids repeated hash-map lookups and vector copies during graph traversal. The extra memory is included in the HNSW index estimate.

## 7. Random-hyperplane LSH

Each LSH table has a set of random hyperplanes. The sign of the dot product with each plane contributes one bit to a binary signature. Vectors with similar directions have a higher chance of sharing a signature. Search gathers IDs from matching buckets across all tables, removes duplicates and ranks candidates using the selected metric.

The method is approximate because vectors in other buckets are not examined. More tables can improve candidate coverage but increase index size and build cost.

## 8. Persistence

The project supports binary save/load for:

- vector collections;
- IVF centroids and inverted lists;
- HNSW node vectors, levels, entry point and graph links;
- LSH hyperplanes and hash buckets.

Load operations validate file markers, dimensions, parameters, counts and graph references before replacing the in-memory index. The files use native binary representations and are intended for this project rather than cross-platform interchange. An ANN index file must be paired with the same collection; a collection checksum is not stored.

## 9. CLI and application

The CLI imports CSV collections, reports collection information, performs exact queries, builds ANN indexes, saves them and queries saved indexes. The Python application hashes document words into fixed-size vectors and ranks sample text files by cosine similarity. It is a small retrieval demonstration, not a learned language-model embedding system.

## 10. Benchmarking

The native benchmark generates vectors and queries from a fixed seed. It measures collection build time, each ANN index build time, average and p95 query latency, Recall@10 and estimated index-owned memory. Exact Top-10 results are the ground truth.

The Python runner supports multiple dataset sizes, dimensions and repetitions. It saves raw runs, averages timing and recall columns, and generates latency and recall plots. The memory estimate is not process RSS; it measures the main dynamic buffers owned by each index and omits allocator/container overhead.

## 11. Tests

The C++ tests cover metric calculations, invalid dimensions, atomic bulk insertion, exact search, approximate search, HNSW recall on a deterministic small dataset, storage persistence and round-trip persistence of all ANN index structures. The test target keeps checks enabled in Release builds.

## 12. Known limitations

- IVF uses random centroid initialisation and fixed-iteration K-means.
- HNSW's visit budget is a deliberate runtime/recall trade-off; parameters need tuning for each dataset.
- LSH can have sparse matching buckets.
- Binary formats are native-endian and do not include checksums.
- The text retrieval example uses feature hashing, not a pretrained embedding model.
