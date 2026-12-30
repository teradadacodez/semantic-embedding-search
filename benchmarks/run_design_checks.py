import argparse
import pathlib

from run_benchmarks import (
    RESULTS, ROOT, find_program, generated_data, joined, machine_details, nlist_values,
    run_program, save,
)

NPROBES = [1, 4, 16, 32, 64]
SAMPLES_PER_CLUSTER = [50, 100, 200]
ROUNDS = [1, 5, 10, 20, 40]


def variants(vectors, nlist):
    yield "training sample", "all vectors", []
    for size in SAMPLES_PER_CLUSTER:
        if size * nlist < vectors:
            yield "training sample", f"{size} per cluster", ["--train", size * nlist]
    for rounds in ROUNDS:
        yield "k-means rounds", f"{rounds} at most", ["--rounds", rounds]
    for metric in ("euclidean", "cosine", "dot"):
        yield "metric", metric, ["--metric", metric]


def measure_index(args, details, files, nlist):
    program = find_program(args.build_dir, "bench_main")
    nprobes = [nprobe for nprobe in NPROBES if nprobe <= nlist]
    rows = []
    for check, way, extra in variants(args.vectors, nlist):
        print(f"{check}: {way}", flush=True)
        metric = [] if "--metric" in extra else ["--metric", "euclidean"]
        command = [
            program, *files, *metric, *extra, "--nlist", nlist, "--nprobe", joined(nprobes),
            "--k", 10,
        ]
        rows += [{"check": check, "way": way, **details, **row} for row in run_program(command)]
    save(args.output / "design_index.csv", rows)


def measure_code(args, details, files, nlist):
    print("heap against full sort, cluster order against input order", flush=True)
    program = find_program(args.build_dir, "bench_design")
    nprobes = [nprobe for nprobe in (8, 32) if nprobe <= nlist]
    command = [program, *files, "--nlist", nlist, "--nprobe", joined(nprobes), "--k", "10,100"]
    rows = [{**row, **details} for row in run_program(command)]
    save(args.output / "design_code.csv", rows)


def main():
    parser = argparse.ArgumentParser(description="Measure the choices explained in DESIGN.md.")
    parser.add_argument("--build-dir", default=ROOT / "build", help="folder with the programs")
    parser.add_argument("--vectors", type=int, default=100000)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--machine", default="", help="a note about the computer")
    parser.add_argument("--output", type=pathlib.Path, default=RESULTS,
                        help="folder for the CSV files")
    args = parser.parse_args()
    if min(args.vectors, args.queries) < 1 or args.seed < 0:
        parser.error("--vectors and --queries must be at least 1, and --seed at least 0")

    base, queries = generated_data(args.vectors, args.queries, args.seed)
    files = ["--base", base, "--queries", queries, "--seed", args.seed]
    details = {
        "dataset": "generated128", "data_kind": "generated", **machine_details(args.machine),
    }
    nlist = nlist_values(args.vectors)[1]
    measure_code(args, details, files, nlist)
    measure_index(args, details, files, nlist)


if __name__ == "__main__":
    main()
