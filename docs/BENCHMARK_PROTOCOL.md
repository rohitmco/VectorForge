# Benchmark protocol

## Dataset and reproducibility

The native benchmark generates Gaussian random float vectors and query vectors
using a fixed seed. Results are repeatable for a given source revision,
compiler, build configuration, and machine, but timings can differ across
hardware and operating systems.

The committed benchmark evidence covers 1,000 and 10,000 vectors at 128 and
256 dimensions, each with 20 queries and three repetitions, plus one
100,000 × 128D run with 20 queries and HNSW efSearch=64. The 100k run is
currently a single raw observation, not a three-run aggregate.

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
    --repeats 3
```

To include 256-dimensional experiments:

```bash
python3 benchmarks/run_benchmarks.py \
    --binary ./build/vf_benchmark \
    --sizes 1000,10000 \
    --dimensions 128,256 \
    --queries 20 \
    --repeats 3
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

The checked-in aggregate is `benchmarks/results.csv`; the twelve
`benchmarks/raw_n*_d*_r*.csv` files preserve the three individual repetitions
for each of the four 1k/10k configurations (128D/256D). The 100k observation
is in `benchmarks/raw_n100000_d128_r1.csv`. It is not included in the current
aggregate or plots. Repeat the 100k run and regenerate the aggregate/plots
before reporting a stable multi-run 100k result.

## Interpreting memory

The `*_index_bytes` fields are estimates based on dynamic buffers owned by
each index. They are not process resident-set-size measurements and may omit
allocator overhead, hash-table bucket arrays and other runtime memory.
`raw_vector_bytes` is `N * D * sizeof(float)`.

## Reporting machine details

For every published benchmark, record the machine/CPU, operating system,
compiler and version, CMake build type, source commit, dataset dimensions,
query count, repetitions, metric and effective index parameters. Do not
attribute results to a machine or compiler unless that environment was
actually recorded. Avoid comparing timings from different machines as if they
were controlled experiments.
