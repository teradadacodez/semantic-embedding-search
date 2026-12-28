import argparse
import csv
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
MARKERS = ["o", "s", "^", "D"]
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
SOFT_INK = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
WHOLE = {"vectors", "k", "nlist", "nprobe", "dimension", "queries", "ivf_bytes", "flat_bytes"}
DECIMAL = {"recall", "ivf_mean_ms", "flat_mean_ms", "build_ms", "comparisons", "speedup"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": SOFT_INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": SOFT_INK,
    "ytick.color": SOFT_INK,
    "lines.linewidth": 2,
    "lines.markersize": 7,
    "lines.markeredgecolor": "white",
    "lines.markeredgewidth": 1,
    "legend.frameon": False,
})


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        sys.exit(f"error: {path} has no rows")
    for row in rows:
        for name in WHOLE:
            row[name] = int(row[name])
        for name in DECIMAL:
            row[name] = float(row[name])
    return rows


def chosen(rows, **wanted):
    return [row for row in rows if all(row[name] == value for name, value in wanted.items())]


def distinct(rows, name):
    return sorted({row[name] for row in rows})


def middle(values):
    ordered = sorted(values)
    half = len(ordered) // 2
    return ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2


def source_line(rows):
    row = rows[0]
    data = "Generated data" if row["data_kind"] == "generated" else f"Dataset {row['dataset']}"
    machine = f"{row['machine']}, {row['cpu']}" if row["machine"] else row["cpu"]
    return (f"{data}, {row['dimension']} dimensions, {row['metric']} metric, "
            f"{row['queries']:,} queries\nMeasured on: {machine}; {row['compiler']}, one thread")


def new_chart(title, x_label, y_label):
    figure, axes = plt.subplots(figsize=(8, 5.2))
    axes.set_title(title, loc="left", fontsize=12, pad=12)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    return figure, axes


def plain_log_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.6g}"))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def powers_between(low, high, steps=(1,)):
    first, last = math.floor(math.log10(low)), math.ceil(math.log10(high))
    return [step * 10.0 ** power for power in range(first, last + 1) for step in steps]


def finish(figure, rows, folder, name):
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.text(0.012, 0.015, source_line(rows), fontsize=8, color=SOFT_INK, va="bottom")
    path = folder / f"{name}.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"saved {path}")


def recall_against_latency(rows, k, folder):
    count = max(distinct(rows, "vectors"))
    rows = chosen(rows, vectors=count, k=k)
    figure, axes = new_chart(f"Recall@{k} against latency, {count:,} vectors",
                             "Mean time per query (ms, log scale)", f"Recall@{k}")
    for nlist, colour, marker in zip(distinct(rows, "nlist"), BLUES, MARKERS):
        line = sorted(chosen(rows, nlist=nlist), key=lambda row: row["nprobe"])
        axes.plot([row["ivf_mean_ms"] for row in line], [row["recall"] for row in line],
                  color=colour, marker=marker, label=f"IVF, nlist {nlist:,}")
    brute_force = middle([row["flat_mean_ms"] for row in rows])
    axes.axvline(brute_force, color=ORANGE, linestyle="--", label="Brute force")
    axes.set_xscale("log")
    times = [row["ivf_mean_ms"] for row in rows] + [brute_force]
    limits = min(times) / 1.3, max(times) * 1.3
    plain_log_ticks(axes.xaxis, powers_between(*limits, steps=(1, 2, 5)))
    axes.set_xlim(limits)
    axes.set_ylim(0, 1.05)
    axes.legend(loc="upper left")
    finish(figure, rows, folder, "recall_vs_latency")


def recall_against_nprobe(rows, k, folder):
    count = max(distinct(rows, "vectors"))
    rows = chosen(rows, vectors=count, k=k)
    figure, axes = new_chart(f"Recall@{k} against clusters searched, {count:,} vectors",
                             "nprobe: clusters searched (log scale)", f"Recall@{k}")
    for nlist, colour, marker in zip(distinct(rows, "nlist"), BLUES, MARKERS):
        line = sorted(chosen(rows, nlist=nlist), key=lambda row: row["nprobe"])
        axes.plot([row["nprobe"] for row in line], [row["recall"] for row in line],
                  color=colour, marker=marker, label=f"nlist {nlist:,}")
    axes.set_xscale("log", base=2)
    largest = max(distinct(rows, "nprobe"))
    plain_log_ticks(axes.xaxis, [2**power for power in range(int(math.log2(largest)) + 1)])
    axes.set_ylim(0, 1.05)
    axes.legend(loc="lower right")
    finish(figure, rows, folder, "recall_vs_nprobe")


def latency_against_size(rows, k, target, folder):
    sizes = distinct(rows, "vectors")
    rows = chosen(rows, k=k)
    figure, axes = new_chart(f"Latency against collection size, IVF at Recall@{k} of "
                             f"{target:g} or more", "Vectors in the collection (log scale)",
                             "Mean time per query (ms, log scale)")
    brute_force = []
    ivf = []
    for count in sizes:
        here = chosen(rows, vectors=count)
        nlist = min(distinct(here, "nlist"), key=lambda value: abs(value - math.sqrt(count)))
        here = chosen(here, nlist=nlist)
        brute_force.append(here[0]["flat_mean_ms"])
        good = [row for row in here if row["recall"] >= target]
        ivf.append(min(good, key=lambda row: row["nprobe"]))
    axes.plot(sizes, brute_force, color=ORANGE, marker="s", label="Brute force")
    axes.plot(sizes, [row["ivf_mean_ms"] for row in ivf], color=BLUE, marker="o",
              label="IVF, nlist close to the square root of N")
    for count, row in zip(sizes, ivf):
        axes.annotate(f"nlist {row['nlist']}, nprobe {row['nprobe']}\nrecall {row['recall']:.3f}",
                      (count, row["ivf_mean_ms"]), xytext=(8, -8), textcoords="offset points",
                      ha="left", va="top", fontsize=8, color=SOFT_INK)
    axes.set_xscale("log")
    axes.set_yscale("log")
    times = brute_force + [row["ivf_mean_ms"] for row in ivf]
    limits = min(times) / 3, max(times) * 1.6
    plain_log_ticks(axes.xaxis, sizes)
    plain_log_ticks(axes.yaxis, powers_between(*limits))
    axes.set_xlim(min(sizes) / 1.8, max(sizes) * 4)
    axes.set_ylim(limits)
    axes.legend(loc="upper left")
    finish(figure, rows, folder, "latency_vs_size")


def build_time_against_nlist(rows, folder):
    figure, axes = new_chart("Build time against number of clusters",
                             "nlist: clusters in the index (log scale)",
                             "Build time (seconds, log scale)")
    seconds = []
    for count, colour, marker in zip(distinct(rows, "vectors"), BLUES[1:], MARKERS):
        here = chosen(rows, vectors=count)
        lists = distinct(here, "nlist")
        times = [chosen(here, nlist=nlist)[0]["build_ms"] / 1000 for nlist in lists]
        seconds += times
        axes.plot(lists, times, color=colour, marker=marker, label=f"{count:,} vectors")
    axes.set_xscale("log")
    axes.set_yscale("log")
    lists = distinct(rows, "nlist")
    plain_log_ticks(axes.xaxis, powers_between(min(lists), max(lists), steps=(1, 2, 5)))
    axes.set_xlim(min(lists) / 1.3, max(lists) * 1.3)
    limits = min(seconds) / 1.6, max(seconds) * 1.6
    plain_log_ticks(axes.yaxis, powers_between(*limits))
    axes.set_ylim(limits)
    axes.legend(loc="upper left")
    finish(figure, rows, folder, "build_time_vs_nlist")


def memory_against_nlist(rows, folder):
    count = max(distinct(rows, "vectors"))
    rows = chosen(rows, vectors=count)
    figure, axes = new_chart(f"Index memory against number of clusters, {count:,} vectors",
                             "nlist: clusters in the index", "Memory (MB)")
    lists = distinct(rows, "nlist")
    sizes = [chosen(rows, nlist=nlist)[0]["ivf_bytes"] / 1e6 for nlist in lists]
    brute_force = rows[0]["flat_bytes"] / 1e6
    places = range(len(lists))
    axes.bar(places, sizes, width=0.45, color=BLUE, label="IVF index")
    axes.axhline(brute_force, color=ORANGE, linestyle="--",
                 label=f"Brute force: {brute_force:.2f} MB")
    for place, size in zip(places, sizes):
        axes.annotate(f"{size:.2f}", (place, max(size, brute_force)), xytext=(0, 5),
                      textcoords="offset points", ha="center", fontsize=9)
    axes.set_xticks(list(places), [f"{nlist:,}" for nlist in lists])
    axes.grid(axis="x", visible=False)
    axes.set_ylim(0, max(sizes) * 1.3)
    axes.legend(loc="upper left", ncols=2)
    finish(figure, rows, folder, "memory_vs_nlist")


def main():
    parser = argparse.ArgumentParser(description="Draw every benchmark plot from a CSV file.")
    parser.add_argument("csv", type=pathlib.Path, nargs="?", default=RESULTS / "generated128.csv")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--target", type=float, default=0.95,
                        help="lowest recall accepted in the latency against size plot")
    args = parser.parse_args()
    if not args.csv.is_file():
        sys.exit(f"error: {args.csv} was not found; run run_benchmarks.py first")
    rows = read_rows(args.csv)
    if args.k not in distinct(rows, "k"):
        sys.exit(f"error: {args.csv} has no rows with K = {args.k}")
    folder = args.csv.parent / args.csv.stem
    folder.mkdir(exist_ok=True)
    recall_against_latency(rows, args.k, folder)
    recall_against_nprobe(rows, args.k, folder)
    latency_against_size(rows, args.k, args.target, folder)
    build_time_against_nlist(rows, folder)
    memory_against_nlist(rows, folder)


if __name__ == "__main__":
    main()
