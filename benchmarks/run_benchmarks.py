import argparse
import csv
import datetime
import math
import os
import pathlib
import platform
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"


def find_program(build_dir, name):
    folder = pathlib.Path(build_dir)
    for candidate in (folder / name, folder / "Release" / f"{name}.exe", folder / f"{name}.exe"):
        if candidate.is_file():
            return candidate
    sys.exit(f"error: {name} was not found in {folder}; build the project first")


def cpu_name():
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    info = pathlib.Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def machine_details(note):
    return {
        "machine": note,
        "cpu": cpu_name(),
        "system": platform.system(),
        "date": datetime.date.today().isoformat(),
    }


def write_fvecs(path, values):
    count, dim = values.shape
    rows = np.empty((count, dim + 1), dtype="<f4")
    rows[:, 0] = np.array([dim], dtype="<i4").view("<f4")[0]
    rows[:, 1:] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    rows.tofile(unfinished)
    os.replace(unfinished, path)


def generated_data(count, query_count, seed):
    dim = 128
    latent = 16
    noise = 0.1
    folder = ROOT / "data" / "generated"
    base_path = folder / f"base_{count}_seed{seed}.fvecs"
    query_path = folder / f"query_{query_count}_seed{seed}.fvecs"
    mixing_seed, base_seed, query_seed = np.random.SeedSequence(seed).spawn(3)
    mixing = np.random.default_rng(mixing_seed).standard_normal((latent, dim)) / math.sqrt(latent)
    for path, size, part_seed in (
        (base_path, count, base_seed),
        (query_path, query_count, query_seed),
    ):
        if path.is_file():
            continue
        rng = np.random.default_rng(part_seed)
        values = rng.standard_normal((size, latent)) @ mixing
        values += noise * rng.standard_normal((size, dim))
        write_fvecs(path, values)
        print(f"wrote {path.relative_to(ROOT)}")
    return base_path, query_path


def nlist_values(count):
    root = math.sqrt(count)
    return sorted({max(1, round(factor * root)) for factor in (0.5, 1, 2, 4)})


def nprobe_values(nlist):
    values = []
    nprobe = 1
    while nprobe < nlist:
        values.append(nprobe)
        nprobe *= 2
    return values + [nlist]


def run_program(command):
    done = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"error: {command[0]} failed\n{done.stderr.strip()}")
    if done.stderr.strip():
        print(done.stderr.strip())
    rows = list(csv.DictReader(done.stdout.splitlines()))
    for row in rows:
        if row["build_type"] != "Release":
            sys.exit(f"error: this is a {row['build_type']} build; benchmarks need Release")
    return rows


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    with open(unfinished, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(unfinished, path)
    print(f"saved {len(rows)} rows to {path}")


def joined(values):
    return ",".join(str(value) for value in values)


def measure_distances(args):
    details = machine_details(args.machine)
    rows = []
    for build_dir in args.distance:
        print(f"measuring the distance code in {build_dir}", flush=True)
        for row in run_program([find_program(build_dir, "bench_distance")]):
            rows.append({**row, **details})
    save(args.output or RESULTS / "distance_speed.csv", rows)


def measure_search(args):
    program = find_program(args.build_dir, "bench_main")
    if args.base:
        base, queries = args.base, args.queries
        dataset, data_kind = args.dataset, "real"
    else:
        base, queries = generated_data(max(args.sizes), args.query_limit, args.seed)
        dataset, data_kind = "generated128", "generated"
    details = {"dataset": dataset, "data_kind": data_kind, **machine_details(args.machine)}
    rows = []
    for count in args.sizes:
        for nlist in nlist_values(count):
            print(f"{count} vectors, nlist {nlist}", flush=True)
            command = [
                program, "--base", base, "--queries", queries, "--metric", args.metric,
                "--limit", count, "--query-limit", args.query_limit, "--seed", args.seed,
                "--nlist", nlist, "--nprobe", joined(nprobe_values(nlist)), "--k", joined(args.k),
                "--repeats", args.repeats,
            ]
            if args.train and args.train < count:
                command += ["--train", max(args.train, nlist)]
            for row in run_program(command):
                if int(row["vectors"]) != count:
                    sys.exit(f"error: {base} holds only {row['vectors']} vectors, not {count}")
                rows.append({**details, **row})
    save(args.output or RESULTS / f"{dataset}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description="Measure IVF search against brute force.")
    parser.add_argument("--build-dir", default=ROOT / "build", help="folder with the programs")
    parser.add_argument("--base", help=".fvecs file with the collection; omit to generate data")
    parser.add_argument("--queries", help=".fvecs file with the queries")
    parser.add_argument("--dataset", help="short name for the data, used as the file name")
    parser.add_argument("--metric", default="euclidean", choices=["euclidean", "dot", "cosine"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--k", type=int, nargs="+", default=[1, 10, 100])
    parser.add_argument("--query-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5, help="rounds of timing")
    parser.add_argument("--train", type=int, help="learn the centres from this many vectors")
    parser.add_argument("--machine", default="", help="a note about the computer")
    parser.add_argument("--output", type=pathlib.Path, help="where to save the CSV file")
    parser.add_argument(
        "--distance", nargs="+", metavar="BUILD_DIR",
        help="measure only the distance code before and after, for each of these builds",
    )
    args = parser.parse_args()
    if len({bool(args.base), bool(args.queries), bool(args.dataset)}) != 1:
        parser.error("--base, --queries and --dataset must be given together")
    if min(args.sizes + args.k + [args.query_limit, args.repeats]) < 1:
        parser.error("--sizes, --k, --query-limit and --repeats must be at least 1")
    if args.distance:
        measure_distances(args)
    else:
        measure_search(args)


if __name__ == "__main__":
    main()
