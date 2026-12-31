# VectorForge assignment checklist

This checklist distinguishes implemented features from benchmark evidence and
manual submission tasks. Statuses below refer to files currently committed in
the repository; do not treat uncommitted local output as submission evidence.

| Requirement | Status | Evidence / location |
|---|---|---|
| Vector storage and bulk insertion | Implemented | `include/vectorforge/storage.hpp`, `src/storage.cpp` |
| Cosine, Euclidean and dot-product metrics | Implemented | `src/metrics.cpp` |
| Exact Top-K baseline | Implemented | `src/exact_search.cpp` |
| IVF / K-means ANN | Implemented | `src/ivf_index.cpp` |
| Multilayer HNSW ANN | Implemented | `src/hnsw_index.cpp` |
| Random-hyperplane LSH ANN | Implemented | `src/lsh_index.cpp` |
| Binary persistence | Implemented | `src/persistence.cpp` and index save/load methods |
| CLI import, info, exact and ANN queries | Implemented | `src/cli.cpp` |
| Automated correctness tests | Implemented | `tests/test_core.cpp`; CI workflow |
| macOS and Ubuntu CI | Verified on latest reported run | GitHub Actions CI |
| Python feature-hashed retrieval example | Implemented | `application/semantic_search.py` |
| Benchmark executable and runner | Implemented | `benchmarks/benchmark.cpp`, `benchmarks/run_benchmarks.py` |
| Committed benchmark evidence | Verified | `benchmarks/results.csv` plus 12 raw repetition CSVs for 1k/10k × 128D/256D |
| 100k benchmark evidence | Outstanding | No 100k raw or aggregate result is committed; do not claim it is complete |
| Benchmark plots | Verified | `benchmarks/latency_comparison*.png`, `benchmarks/recall*.png` |
| Project report | Updated draft | `docs/PROJECT_REPORT.md` |
| Demo recording | Outstanding manual task | Follow `docs/DEMO_SCRIPT.md` |

## Before submission

1. If the assignment explicitly requires 100k-vector results, run the 100k
   experiment, inspect its raw repetitions and aggregate, then commit the
   evidence and update the report. Current evidence covers 1k and 10k at
   128D and 256D only.
2. Review the implementation and be prepared to explain IVF, HNSW, LSH,
   persistence, benchmark methodology, and measured trade-offs.
3. Record the actual project demonstration video and submit it through the
   required course/assignment channel. The repository does not claim a video
   exists.
