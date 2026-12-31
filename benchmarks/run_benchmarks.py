#!/usr/bin/env python3
"""Run VectorForge benchmarks and create latency/recall plots."""

import argparse
import csv
import statistics
import subprocess
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "matplotlib is required for benchmark plotting. "
        "Install dependencies with: python3 -m pip install -r requirements.txt"
    ) from exc

TIME_COLUMNS = [
    "storage_build_ms", "ivf_build_ms", "hnsw_build_ms", "lsh_build_ms",
    "exact_query_avg_ms", "ivf_query_avg_ms", "hnsw_query_avg_ms",
    "lsh_query_avg_ms", "exact_query_p95_ms", "ivf_query_p95_ms",
    "hnsw_query_p95_ms", "lsh_query_p95_ms",
]
RECALL_COLUMNS = ["ivf_recall_at_10", "hnsw_recall_at_10", "lsh_recall_at_10"]
MEMORY_COLUMNS = ["raw_vector_bytes", "ivf_index_bytes", "hnsw_index_bytes", "lsh_index_bytes"]


def run_one(binary, size, dimension, queries, output_dir, repeat):
    raw_file = output_dir / f"raw_n{size}_d{dimension}_r{repeat}.csv"
    subprocess.run(
        [str(binary), str(size), str(dimension), str(raw_file), str(queries)],
        check=True,
    )
    with raw_file.open(newline="") as file:
        return next(csv.DictReader(file))


def average_rows(rows):
    result = dict(rows[0])
    for column in TIME_COLUMNS + RECALL_COLUMNS:
        result[column] = str(statistics.mean(float(row[column]) for row in rows))
    # Memory figures are structural estimates and should not vary between runs.
    return result


def save_plots(rows, output_dir, dimension, suffix=""):
    selected = [row for row in rows if int(row["dimension"]) == dimension]
    sizes = [int(row["vectors"]) for row in selected]

    latency_columns = [
        ("exact_query_avg_ms", "Exact search"),
        ("ivf_query_avg_ms", "IVF"),
        ("hnsw_query_avg_ms", "HNSW"),
        ("lsh_query_avg_ms", "LSH"),
    ]
    plt.figure()
    for column, label in latency_columns:
        plt.plot(sizes, [float(row[column]) for row in selected], marker="o", label=label)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of vectors")
    plt.ylabel("Average query latency (ms)")
    plt.title(f"Query latency (dimension={dimension})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / f"latency_comparison{suffix}.png", dpi=160)
    plt.close()

    plt.figure()
    for column, label in zip(RECALL_COLUMNS, ["IVF", "HNSW", "LSH"]):
        plt.plot(sizes, [float(row[column]) for row in selected], marker="o", label=label)
    plt.xscale("log")
    plt.ylim(0, 1.05)
    plt.xlabel("Number of vectors")
    plt.ylabel("Recall@10")
    plt.title(f"Recall@10 (dimension={dimension})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / f"recall{suffix}.png", dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Run VectorForge benchmarks")
    parser.add_argument("--binary", default="./build/vf_benchmark")
    parser.add_argument("--sizes", default="1000,10000,100000")
    parser.add_argument("--dimensions", default="128")
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", default="benchmarks/results.csv")
    args = parser.parse_args()

    if args.queries <= 0 or args.repeats <= 0:
        parser.error("--queries and --repeats must be positive")
    sizes = [int(value) for value in args.sizes.split(",")]
    dimensions = [int(value) for value in args.dimensions.split(",")]
    if any(value <= 0 for value in sizes + dimensions):
        parser.error("sizes and dimensions must be positive")

    output_file = Path(args.output)
    output_dir = output_file.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    binary = Path(args.binary).resolve()
    rows = []

    for dimension in dimensions:
        for size in sizes:
            print(f"Benchmarking {size:,} vectors, dimension {dimension}...")
            repetitions = [
                run_one(binary, size, dimension, args.queries, output_dir, repeat + 1)
                for repeat in range(args.repeats)
            ]
            rows.append(average_rows(repetitions))

    with output_file.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for dimension in dimensions:
        suffix = f"_d{dimension}" if len(dimensions) > 1 else ""
        save_plots(rows, output_dir, dimension, suffix)

    print(f"Saved {len(rows)} aggregated benchmark rows to {output_file}")
    print("Memory columns are estimates of index-owned buffers, not process RSS.")
    print("Repeat runs are averaged; use the raw_*.csv files to inspect each run.")


if __name__ == "__main__":
    main()
