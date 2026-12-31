# VectorForge assignment checklist

This checklist reflects the current repository state. The demo video is intentionally not included, as requested.

| Requirement | Status | Where to find it |
|---|---|---|
| Vector storage and bulk insertion | Complete | `include/vectorforge/storage.hpp`, `src/storage.cpp` |
| Cosine, Euclidean and dot-product metrics | Complete | `src/metrics.cpp` |
| Exact Top-K baseline | Complete | `src/exact_search.cpp` |
| IVF / K-means ANN | Complete | `src/ivf_index.cpp` |
| Multilayer HNSW ANN | Complete | `src/hnsw_index.cpp` |
| Random-hyperplane LSH ANN | Complete | `src/lsh_index.cpp` |
| Binary persistence for vectors and ANN indexes | Complete | `src/persistence.cpp` and index `save/load` methods |
| CLI for import, exact query, index build and ANN query | Complete | `src/cli.cpp` |
| Benchmark at 1k, 10k and 100k vectors | Complete | `benchmarks/results.csv`, `benchmarks/raw_*.csv` |
| 128- and 256-dimensional experiments | Complete | `benchmarks/results.csv` |
| Build time, average/p95 latency, Recall@10 and memory estimates | Complete | Native benchmark and CSV output |
| Latency and recall plots | Complete | `benchmarks/*.png` |
| Practical retrieval example | Complete | `application/semantic_search.py` |
| Correctness and persistence tests | Complete | `tests/test_core.cpp` |
| README and design explanation | Complete | `README.md`, `DESIGN.md` |
| Project report | Complete draft; student details/reflection remain personal | `docs/PROJECT_REPORT.md` |
| Demo video | Script ready; video must be recorded by student | `docs/DEMO_SCRIPT.md` |

## Before handing it in

1. Add your name, roll number and chapter/course information to the report.
2. Rerun the benchmark on the computer you will use for the evaluation and replace the sample environment details if necessary.
3. Read through the HNSW, IVF and LSH implementations and make sure you can explain their parameters and trade-offs.
4. Write the personal learning reflection in your own words.
