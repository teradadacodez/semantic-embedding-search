import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_benchmarks import find_program, nprobe_values, write_fvecs

FOLDER = ROOT / "data" / "papers"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTORS = "papers.fvecs"
QUERIES = "queries.fvecs"
IVF_INDEX = "papers_ivf.vfidx"
FLAT_INDEX = "papers_flat.vfidx"
PAPERS = "papers.jsonl"
SUMMARY = "corpus.json"

SEARCH_NUMBERS = re.compile(r"(\S+) queries, (\S+) ms and (\S+) of (\S+) vectors compared")

__all__ = [
    "FLAT_INDEX", "FOLDER", "IVF_INDEX", "MODEL", "PAPERS", "QUERIES", "ROOT", "SUMMARY",
    "VECTORS", "embed", "find_program", "load_model", "nprobe_values", "read_lines", "run_vf",
    "search", "write_fvecs", "write_text",
]


def load_model(name):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        sys.exit(f"error: {error}; run: python -m pip install -r app/requirements.txt")
    return SentenceTransformer(name)


def embed(model, texts, progress=False):
    vectors = model.encode(
        texts, batch_size=64, convert_to_numpy=True, show_progress_bar=progress
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
        sys.exit("error: the text model did not return one finite vector per text")
    return vectors


def run_vf(program, folder, arguments):
    command = [str(program)] + [str(argument) for argument in arguments]
    done = subprocess.run(
        command, cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if done.returncode != 0:
        sys.exit(f"error: vf {arguments[0]} failed\n{done.stderr.strip()}")
    return done


def search(program, folder, index, queries, k, nprobe=None):
    arguments = ["search", "--index", index, "--queries", queries, "--k", k]
    if nprobe is not None:
        arguments += ["--nprobe", nprobe]
    done = run_vf(program, folder, arguments)
    numbers = SEARCH_NUMBERS.search(done.stderr)
    if numbers is None:
        sys.exit(f"error: vf search printed no summary\n{done.stderr.strip()}")
    results = [[] for _ in range(int(numbers[1]))]
    for line in done.stdout.splitlines()[1:]:
        query, _, paper, score = line.split()
        results[int(query)].append((int(paper), float(score)))
    return {"results": results, "ms": float(numbers[2]), "compared": float(numbers[3])}


def write_text(path, text):
    unfinished = path.with_suffix(".part")
    unfinished.write_text(text, encoding="utf-8", newline="\n")
    os.replace(unfinished, path)


def read_lines(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]
