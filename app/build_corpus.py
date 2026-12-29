import argparse
import contextlib
import io
import json
import math
import pathlib
import random
import sys
import zipfile

import papers


@contextlib.contextmanager
def open_snapshot(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".json")]
            if len(names) != 1:
                sys.exit(f"error: {path} must hold one .json file, found {len(names)}")
            with archive.open(names[0]) as file:
                yield io.TextIOWrapper(file, encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as file:
            yield file


def matching_papers(lines, categories):
    wanted = set(categories)
    for number, line in enumerate(lines, start=1):
        if not any(category in line for category in wanted):
            continue
        try:
            record = json.loads(line)
            found = wanted.intersection(record["categories"].split())
            title = " ".join(record["title"].split())
            abstract = " ".join(record["abstract"].split())
            link = f"https://arxiv.org/abs/{record['id']}"
        except (ValueError, KeyError, TypeError, AttributeError):
            sys.exit(f"error: line {number} is not a paper from the arXiv dataset")
        if found and title and abstract:
            yield {"title": title, "abstract": abstract, "link": link}


def random_sample(items, size, seed):
    rng = random.Random(seed)
    sample = []
    seen = 0
    for item in items:
        seen += 1
        if len(sample) < size:
            sample.append(item)
        else:
            place = rng.randrange(seen)
            if place < size:
                sample[place] = item
    rng.shuffle(sample)
    return sample, seen


def recall(found, exact):
    hits = 0
    total = 0
    for ours, truth in zip(found, exact):
        true_ids = {paper for paper, _ in truth}
        hits += len(true_ids.intersection(paper for paper, _ in ours))
        total += len(true_ids)
    return hits / total


def choose_nprobe(program, folder, nlist, k, target):
    exact = papers.search(program, folder, papers.FLAT_INDEX, papers.QUERIES, k)
    print(f"brute force: {exact['ms']:.3f} ms per query")
    for nprobe in papers.nprobe_values(nlist):
        found = papers.search(program, folder, papers.IVF_INDEX, papers.QUERIES, k, nprobe)
        reached = recall(found["results"], exact["results"])
        print(f"nprobe {nprobe}: Recall@{k} {reached:.3f}, {found['ms']:.3f} ms per query, "
              f"{found['compared']:.0f} papers compared")
        if reached >= target or nprobe == nlist:
            return nprobe, reached


def build(args, load_model):
    program = papers.find_program(args.build_dir, "vf")
    if not args.input.is_file():
        sys.exit(f"error: {args.input} was not found; the README says where to download it")
    print(f"reading {args.input}", flush=True)
    with open_snapshot(args.input) as lines:
        sample, seen = random_sample(
            matching_papers(lines, args.categories), args.papers + args.queries, args.seed
        )
    print(f"{seen} papers are in {', '.join(args.categories)}")
    if len(sample) < args.papers + args.queries:
        sys.exit(f"error: {args.papers} papers and {args.queries} test queries were asked for, "
                 f"but only {seen} papers match")
    kept, held_out = sample[:args.papers], sample[args.papers:]

    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    (folder / papers.SUMMARY).unlink(missing_ok=True)

    model = load_model(papers.MODEL)
    print(f"turning {len(kept)} papers into vectors", flush=True)
    texts = [f"{paper['title']}. {paper['abstract']}" for paper in kept]
    vectors = papers.embed(model, texts, progress=True)
    papers.write_fvecs(folder / papers.VECTORS, vectors)
    titles = [paper["title"] for paper in held_out]
    papers.write_fvecs(folder / papers.QUERIES, papers.embed(model, titles))
    papers.write_text(folder / papers.PAPERS, "".join(
        json.dumps({"id": number, "title": paper["title"], "link": paper["link"]},
                   ensure_ascii=False) + "\n"
        for number, paper in enumerate(kept)
    ))

    nlist = args.nlist or max(1, round(math.sqrt(len(kept))))
    common = ["--input", papers.VECTORS, "--metric", "cosine"]
    for index, extra in (
        (papers.FLAT_INDEX, ["--type", "flat"]),
        (papers.IVF_INDEX, ["--type", "ivf", "--nlist", nlist, "--seed", args.seed]),
    ):
        print(papers.run_vf(
            program, folder, ["build", "--output", index, *common, *extra]
        ).stdout.strip(), flush=True)

    k = min(10, len(kept))
    nprobe, reached = choose_nprobe(program, folder, nlist, k, args.recall)
    summary = {
        "model": papers.MODEL, "papers": len(kept), "dimension": vectors.shape[1],
        "categories": args.categories, "seed": args.seed, "nlist": nlist, "nprobe": nprobe,
        "k": k, "recall": round(reached, 4), "test_queries": len(held_out),
    }
    papers.write_text(folder / papers.SUMMARY, json.dumps(summary, indent=2) + "\n")
    print(f"the paper search will use nprobe {nprobe}; everything is saved in {folder}")


def main(arguments=None, load_model=papers.load_model):
    parser = argparse.ArgumentParser(description="Prepare arXiv papers for searching.")
    parser.add_argument("--input", type=pathlib.Path, required=True,
                        help="the arXiv dataset from Kaggle, as .json or .zip")
    parser.add_argument("--output", type=pathlib.Path, default=papers.FOLDER)
    parser.add_argument("--build-dir", default=papers.ROOT / "build",
                        help="folder with the vf program")
    parser.add_argument("--categories", nargs="+",
                        default=["cs.LG", "cs.DB", "cs.CL", "cs.CV", "cs.IR"])
    parser.add_argument("--papers", type=int, default=20000)
    parser.add_argument("--queries", type=int, default=1000,
                        help="papers left out of the index; their titles test the recall")
    parser.add_argument("--nlist", type=int, help="clusters; the default is the square root")
    parser.add_argument("--recall", type=float, default=0.95,
                        help="use the smallest nprobe tried that reaches this Recall@10")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(arguments)
    if min(args.papers, args.queries, args.nlist or 1) < 1 or args.seed < 0:
        parser.error("--papers, --queries and --nlist must be at least 1, and --seed at least 0")
    if not 0 < args.recall <= 1:
        parser.error("--recall must be above 0 and at most 1")
    args.output = args.output.resolve()
    build(args, load_model)


if __name__ == "__main__":
    main()
