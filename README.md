# VectorForge

**A student-built vector search engine in C++20.**

VectorForge is an educational project that implements vector storage, similarity calculations, exact nearest-neighbour search and three approximate nearest-neighbour (ANN) methods without using a ready-made vector indexing library.

The main goal is to understand how the algorithms work and compare their speed, recall, build cost and memory use. It is a college-level implementation, not a production vector database.

## Benchmark Highlights (128D, 20 queries, `efSearch = 64`)

Measured on AppleClang (macOS) in Release mode (`benchmarks/scaling/results.csv`):

| Vectors | Exact Avg (ms) | IVF Avg (ms) | HNSW Avg (ms) | LSH Avg (ms) | IVF Recall@10 | HNSW Recall@10 | LSH Recall@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.152 | 0.079 | 0.125 | 0.050 | 0.505 | 0.985 | 0.170 |
| 10,000 | 1.440 | 0.801 | 0.268 | 0.245 | 0.445 | 0.550 | 0.245 |
| 100,000 | 18.811 | 10.421 | 0.693 | 2.885 | 0.400 | 0.225 | 0.235 |

At fixed `efSearch = 64`, HNSW recall drops to `0.225` at 100k on 128-D Gaussian vectors; raising `efSearch` from `64` to `512` on 10k vectors (`benchmarks/sweeps/hnsw_ef_10k.csv`) increases Recall@10 from `0.550` (`0.268 ms`) to `1.000` (`0.982 ms`, vs `1.466 ms` exact).

![Recall@10](benchmarks/scaling/recall.png)

## Parameter sweeps

Scope: 10,000 vectors, 128 dimensions, 100 queries. Parameter sweeps at 100,000 vectors were skipped because of build time. Data: `benchmarks/sweeps/`.
Full tables are in [the project report](docs/PROJECT_REPORT.md).

![Recall vs latency](benchmarks/sweeps/sweep_recall_vs_latency_10k.png)

![Recall vs memory](benchmarks/sweeps/sweep_recall_vs_memory_10k.png)

## Features

- Fixed-dimensional vector storage with unique 64-bit IDs.
- Single and bulk insertion, lookup, deletion and snapshots.
- Cosine similarity, dot product and Euclidean distance.
- Exact brute-force Top-K search.
- IVF using K-means clustering.
- Multilayer HNSW graph search.
- Random-hyperplane LSH.
- Binary save/load for vector collections and all three ANN indexes.
- C++ command-line interface and library API.
- Reproducible benchmark program with average and p95 query latency, Recall@10, build time and index memory estimates.
- Python plots and a small text-document retrieval example.

No FAISS, hnswlib, Annoy, ChromaDB, Milvus, Pinecone or other external ANN/vector-index implementation is used.

## Folder structure

```text
VectorForge/
├── include/vectorforge/       # Public C++ headers
├── src/                       # Storage, metrics, indexes, persistence and CLI
├── tests/                     # Correctness and persistence tests
├── examples/                  # Small C++ example
├── benchmarks/                # Native benchmark, Python runner, CSV and plots
├── application/               # Feature-hashed document retrieval example
├── docs/                      # Project report and benchmark protocol
├── CMakeLists.txt
├── README.md
└── DESIGN.md
```

## Requirements

- C++20 compiler (GCC 11+, Clang 14+ or recent MSVC)
- CMake 3.20+
- Python 3.9+
- Python packages in `requirements.txt` for plots

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Run the example:

```bash
./build/vectorforge_demo
```

## Library example

```cpp
#include <iostream>
#include <vectorforge/vectorforge.hpp>

int main() {
    vf::VectorStorage storage(3);
    storage.insert(1, {1.0f, 0.0f, 0.0f});
    storage.insert(2, {0.9f, 0.1f, 0.0f});
    storage.insert(3, {0.0f, 1.0f, 0.0f});

    const auto answer = vf::brute_force_search(
        storage, {1.0f, 0.0f, 0.0f}, 2, vf::Metric::Cosine);
    for (const auto& result : answer)
        std::cout << result.id << " " << result.score << '\n';
}
```

All search methods return results sorted from best to worst. Euclidean distance is stored as a negative score so the same descending order can be used for all metrics.

## Command-line usage

Import a CSV file with no header. Each line contains an ID followed by its coordinates:

```text
101,0.1,0.2,0.3
102,0.4,0.5,0.6
```

Import and inspect a collection:

```bash
./build/vf_cli import vectors.csv collection.vf 3
./build/vf_cli info collection.vf
./build/vf_cli query collection.vf cosine 2 "0.1,0.2,0.3"
```

Build and query ANN indexes:

```bash
# IVF: number of clusters is supplied to both build and query.
./build/vf_cli ivf-build collection.vf collection.ivf 8
./build/vf_cli ivf-query collection.vf collection.ivf 8 cosine 5 3 "0.1,0.2,0.3"

# HNSW uses M=12 and efConstruction=100 in the CLI (optional metric: cosine, dot, euclidean).
./build/vf_cli hnsw-build collection.vf collection.hnsw
./build/vf_cli hnsw-query collection.vf collection.hnsw cosine 5 128 "0.1,0.2,0.3"

# LSH uses 16 tables and 8 bits per table in the CLI.
./build/vf_cli lsh-build collection.vf collection.lsh
./build/vf_cli lsh-query collection.vf collection.lsh cosine 5 "0.1,0.2,0.3"
```

An index file must be used with the same vector collection from which it was built. If vectors are inserted, removed or changed, rebuild the corresponding ANN index. Index load checks the stored format and parameters, but it does not compare a checksum of the collection.

## Algorithms

| Method | Main idea | Parameters |
|---|---|---|
| Exact | Score every stored vector and select the best K | K |
| IVF | Cluster vectors with K-means, then search selected inverted lists | cluster count, iterations, nprobe |
| HNSW | Greedy graph traversal over multiple randomly assigned levels | M, efConstruction, efSearch |
| LSH | Random hyperplanes form binary signatures; matching buckets supply candidates | tables, bits per table |

See [DESIGN.md](DESIGN.md) for implementation details and complexity notes. The requirement-by-requirement status is in [docs/ASSIGNMENT_CHECKLIST.md](docs/ASSIGNMENT_CHECKLIST.md).

## Run benchmarks

Install plotting dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the default 128-dimensional experiment:

```bash
python3 benchmarks/run_benchmarks.py \
    --binary ./build/vf_benchmark \
    --sizes 1000,10000,100000 \
    --dimensions 128 \
    --queries 20 \
    --repeats 3 \
    --output benchmarks/scaling/results.csv
```

To check a second dimension:

```bash
python3 benchmarks/run_benchmarks.py \
    --binary ./build/vf_benchmark \
    --sizes 1000,10000 \
    --dimensions 128,256 \
    --queries 20 \
    --repeats 3 \
    --output benchmarks/extended/results.csv
```

The script writes raw run CSVs, an aggregated `results.csv`, a latency comparison plot and a Recall@10 plot. Each query set is generated from a fixed random seed. Exact search provides the ground truth. Recall@10 is the number of returned approximate IDs that also occur in the exact Top-10, divided by 10.

The repository contains two benchmark series; keep their environments and
aggregates distinct when comparing them.

- The original 1k/10k series covers 128D and 256D, with 20 queries and three
  repetitions per configuration. Its aggregate is `benchmarks/results.csv`
  and its plots are `benchmarks/latency_comparison*.png` and
  `benchmarks/recall*.png`.
- The scaling series covers 1k, 10k and 100k at 128D, with 20 queries and
  three repetitions per size. Its aggregate is
  `benchmarks/scaling/results.csv`; raw runs and plots are in
  `benchmarks/scaling/`.
- The 10k HNSW efSearch sweep is in `benchmarks/sweeps/hnsw_ef_10k.csv`
  with a recall/latency plot in `benchmarks/sweeps/`.
- `benchmarks/raw_n100000_d128_r1.csv` is an earlier standalone 100k run.
  It is separate from the three-run scaling series and should not be mixed
  into that aggregate.

The scaling series' 100k HNSW result is 0.693 ms average latency at
Recall@10 0.225 for efSearch=64. The 10k sweep reaches Recall@10 1.000 at
efSearch=512 with 0.982 ms average latency, compared with 1.466 ms exact
search. These are measured observations, not universal performance guarantees.

The memory columns are estimates of buffers owned by the index implementations. They do not include all allocator metadata, the storage hash map, process overhead or operating-system page cache. Benchmark numbers depend on the computer and compiler; rerun on the machine used for your presentation and report its specifications.

## Small document retrieval example

The `application` folder contains a basic document search example. It hashes words into 256-dimensional vectors and ranks documents with cosine similarity:

```bash
python3 application/semantic_search.py "graph nearest neighbour search" --top-k 3
```

This is a simple feature-hashing demonstration, not a trained semantic embedding model. It is included to show one practical use of vector similarity search.

## Limitations

- IVF uses a basic Lloyd K-means implementation with random input-vector initial centroids. K-means++ and multiple restarts could improve clustering.
- HNSW recall depends strongly on M, efConstruction, efSearch and the dataset.
- Random-hyperplane LSH can return few candidates when matching buckets are sparse.
- Binary formats use the host's native integer and float representation; they are intended for this project, not as a portable interchange standard.
- Index files are tied to the vector collection used to build them; collection checksums are not currently stored.
- The document example uses feature hashing rather than a learned embedding model.

The project deliberately keeps these trade-offs visible so they can be discussed during evaluation.
