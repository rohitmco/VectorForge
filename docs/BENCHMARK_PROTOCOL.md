# Benchmark protocol

## Dataset and reproducibility

The native benchmark generates Gaussian random float vectors and query vectors
using a fixed seed. Results are repeatable for a given source revision,
compiler, build configuration, and machine, but timings can differ across
hardware and operating systems.

Two separate benchmark series are committed. The original series covers
1,000 and 10,000 vectors at 128D and 256D, with 20 queries and three
repetitions per configuration. The scaling series covers 1,000, 10,000 and
100,000 vectors at 128D, also with 20 queries and three repetitions per
configuration. A separate 10k HNSW efSearch sweep evaluates efSearch values
64, 128, 256 and 512. Keep the two series' aggregates separate because they
come from different executions.

## Measurements

For each dataset the native benchmark records:

- vector collection insertion time;
- IVF, HNSW and LSH index build time;
- average and p95 query latency for exact and approximate search;
- Recall@10 for each approximate method against exact cosine Top-10;
- raw vector bytes and estimated bytes owned by each ANN index.

Recall@10 is the number of approximate Top-10 IDs that also appear in the
exact Top-10 divided by 10. If fewer than ten candidates are returned, missing
candidates count as misses.

## Run commands

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m pip install -r requirements.txt

python3 benchmarks/run_benchmarks.py \
    --binary ./build/vf_benchmark \
    --sizes 1000,10000,100000 \
    --dimensions 128 \
    --queries 20 \
    --repeats 3 \
    --output benchmarks/scaling/results.csv
```

To include 256-dimensional experiments:

```bash
python3 benchmarks/run_benchmarks.py \
    --binary ./build/vf_benchmark \
    --sizes 1000,10000 \
    --dimensions 128,256 \
    --queries 20 \
    --repeats 3 \
    --output benchmarks/extended/results.csv
```

The runner writes one raw CSV per repetition, an aggregated CSV at the
requested output path (default: `benchmarks/results.csv`), and latency and
recall plots for each requested dimension. Confirm the generated files are
present and inspect them before referencing them in the report. Generated
files are not submission evidence until committed.

## Index parameters

The benchmark executable's actual defaults and CLI arguments are authoritative.
Record the source revision and the effective parameters with each experiment.
In particular, record HNSW M, efConstruction and efSearch; do not assume a
construction visit budget or cite older parameter values unless they are
present in the exact source revision being benchmarked.

The original-series aggregate is `benchmarks/results.csv`, with twelve raw
repetitions for the four 1k/10k configurations (128D/256D). The scaling-series
aggregate is `benchmarks/scaling/results.csv`, with nine raw repetitions
covering 1k/10k/100k at 128D and plots in `benchmarks/scaling/`. The HNSW
parameter sweep is `benchmarks/sweeps/hnsw_ef_10k.csv`; it records the
10k × 128D results for efSearch 64, 128, 256 and 512. The earlier standalone
`benchmarks/raw_n100000_d128_r1.csv` is a separate observation and must not
be folded into either aggregate.

## Interpreting memory

The `*_index_bytes` fields are estimates based on dynamic buffers owned by
each index. They are not process resident-set-size measurements and may omit
allocator overhead, hash-table bucket arrays and other runtime memory.
`raw_vector_bytes` is `N * D * sizeof(float)`.

## Recorded environment metadata

The benchmark execution environment recorded in the development session was:

- Operating system family: macOS (the exact macOS release was not captured).
- Machine hostname: `Ms-MacBook-Air`; the exact MacBook Air model and CPU/chip were not captured.
- Compiler: AppleClang (`/usr/bin/c++`); the exact compiler version was not captured.
- Language/build configuration: C++20, CMake `Release`.
- CMake version: not captured.
- Per-run source revision: not captured consistently for the committed original, scaling, standalone-100k and parameter-sweep datasets. The commit that added a CSV to Git is not necessarily the source revision used to generate it, so it is not presented as benchmark provenance.

These omissions are historical metadata gaps. Do not infer or backfill the missing values from the current machine or the CSV commit dates. For future runs, record the exact output of `sw_vers`, `uname -a`, `sysctl -n machdep.cpu.brand_string`, `c++ --version`, `cmake --version`, `git rev-parse HEAD`, and `grep CMAKE_BUILD_TYPE build/CMakeCache.txt` alongside the raw CSVs.

## Reporting machine details

For every published benchmark, record the machine/CPU, operating system,
compiler and version, CMake build type, source commit, dataset dimensions,
query count, repetitions, metric and effective index parameters. Do not
attribute results to a machine or compiler unless that environment was
actually recorded. Avoid comparing timings from different machines as if they
were controlled experiments.
