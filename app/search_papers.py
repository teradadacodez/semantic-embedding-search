import argparse
import json
import pathlib
import sys
import tempfile

import papers


def load_corpus(folder):
    needed = [papers.SUMMARY, papers.PAPERS, papers.IVF_INDEX, papers.FLAT_INDEX]
    missing = [name for name in needed if not (folder / name).is_file()]
    if missing:
        sys.exit(f"error: {folder} has no {', '.join(missing)}; run app/build_corpus.py first")
    summary = json.loads((folder / papers.SUMMARY).read_text(encoding="utf-8"))
    details = papers.read_lines(folder / papers.PAPERS)
    if [paper["id"] for paper in details] != list(range(summary["papers"])):
        sys.exit(f"error: {papers.PAPERS} does not match the index; run app/build_corpus.py again")
    return summary, details


def answer(program, folder, model, question, k, nprobe):
    vector = papers.embed(model, [question])
    with tempfile.TemporaryDirectory(dir=folder, prefix="question_") as place:
        path = pathlib.Path(place) / "question.fvecs"
        papers.write_fvecs(path, vector)
        query = path.relative_to(folder)
        ivf = papers.search(program, folder, papers.IVF_INDEX, query, k, nprobe)
        flat = papers.search(program, folder, papers.FLAT_INDEX, query, k)
    return ivf, flat


def show(question, details, ivf, flat, nprobe):
    found = ivf["results"][0]
    exact = flat["results"][0]
    found_ids = {paper for paper, _ in found}
    missed = [(paper, score) for paper, score in exact if paper not in found_ids]
    print(f"\nQuestion: {question}\n")
    for rank, (paper, score) in enumerate(found, start=1):
        print(f"{rank:>3}  {score:.3f}  {details[paper]['title']}")
        print(f"            {details[paper]['link']}")
    if not found:
        print("The clusters searched hold no papers; try a larger --nprobe.")
    print(f"\n{'':<17}{f'IVF, nprobe {nprobe}':>18}{'brute force':>18}")
    ivf_time, flat_time = f"{ivf['ms']:.3f} ms", f"{flat['ms']:.3f} ms"
    print(f"{'search time':<17}{ivf_time:>18}{flat_time:>18}")
    print(f"{'papers compared':<17}{ivf['compared']:>18,.0f}{flat['compared']:>18,.0f}")
    print(f"IVF found {len(exact) - len(missed)} of the {len(exact)} true closest papers.")
    for paper, score in missed:
        print(f"  missed: {score:.3f}  {details[paper]['title']}")


def typed_questions():
    print("Type a question, or press Enter on an empty line to stop.")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            return
        if not question:
            return
        yield question


def questions_from(args):
    if args.file:
        try:
            lines = args.file.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as error:
            sys.exit(f"error: cannot read {args.file}: {error}")
        return [line.strip() for line in lines if line.strip()]
    if args.question:
        question = " ".join(args.question).strip()
        if not question:
            sys.exit("error: the question is empty")
        return [question]
    return typed_questions()


def main(arguments=None, load_model=papers.load_model):
    parser = argparse.ArgumentParser(description="Find research papers about a question.")
    parser.add_argument("question", nargs="*", help="leave out to type questions one by one")
    parser.add_argument("--file", type=pathlib.Path, help="a text file with one question per line")
    parser.add_argument("--folder", type=pathlib.Path, default=papers.FOLDER,
                        help="where app/build_corpus.py saved its files")
    parser.add_argument("--build-dir", default=papers.ROOT / "build",
                        help="folder with the vf program")
    parser.add_argument("--k", type=int, default=10, help="papers to show")
    parser.add_argument("--nprobe", type=int, help="clusters to search")
    args = parser.parse_args(arguments)
    if args.k < 1 or (args.nprobe is not None and args.nprobe < 1):
        parser.error("--k and --nprobe must be at least 1")
    if args.file and args.question:
        parser.error("give a question or --file, not both")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    folder = args.folder.resolve()
    program = papers.find_program(args.build_dir, "vf")
    summary, details = load_corpus(folder)
    nprobe = min(args.nprobe or summary["nprobe"], summary["nlist"])
    questions = questions_from(args)
    model = load_model(summary["model"])
    for question in questions:
        ivf, flat = answer(program, folder, model, question, args.k, nprobe)
        show(question, details, ivf, flat, nprobe)


if __name__ == "__main__":
    main()
