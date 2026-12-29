import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
import zipfile

import numpy as np

BUILD_DIR = pathlib.Path(sys.argv.pop(1)).resolve()
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "app"))

import build_corpus
import papers

DIM = 24
TOPICS = ["graph", "speech", "robot", "protein", "query", "vision"]


class MadeUpModel:
    def encode(self, texts, **_):
        rows = []
        for text in texts:
            row = np.full(DIM, 0.01)
            for word in text.lower().replace(".", " ").split():
                seed = int.from_bytes(word.encode("utf-8"), "little") % 1000003
                row += np.random.default_rng(seed).standard_normal(DIM)
            rows.append(row)
        return np.array(rows, dtype=np.float32)


def made_up_model(name):
    assert name == papers.MODEL
    return MadeUpModel()


def record(number, categories="cs.LG stat.ML"):
    topic = TOPICS[number % len(TOPICS)]
    return {
        "id": f"2101.{number:05d}", "title": f"{topic} study\n  number{number}",
        "abstract": f"  We look at {topic} {topic}\nétude{number % 7}. ", "categories": categories,
    }


def run(function, *arguments):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function([str(argument) for argument in arguments], load_model=made_up_model)
    return out.getvalue()


def message(function, *arguments):
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            run(function, *arguments)
    except SystemExit as stop:
        return f"{stop.code} {errors.getvalue()}"
    return ""


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.place = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.place.name)
        cls.snapshot = cls.root / "arxiv.json"
        records = [record(n) for n in range(400)]
        records += [record(n, "hep-th") for n in range(400, 440)]
        records += [record(n, "math.CO cs.DB") for n in range(440, 460)]
        cls.lines = [json.dumps(item) + "\n" for item in records]
        cls.snapshot.write_text("".join(cls.lines), encoding="utf-8")
        cls.folder = cls.root / "papers"
        cls.printed = run(build_corpus.main, *cls.build_arguments())

    @classmethod
    def tearDownClass(cls):
        cls.place.cleanup()

    @classmethod
    def build_arguments(cls, folder=None, snapshot=None, count=300):
        return ["--input", snapshot or cls.snapshot, "--output", folder or cls.folder,
                "--build-dir", BUILD_DIR, "--papers", count, "--queries", 50]

    def summary(self):
        return json.loads((self.folder / papers.SUMMARY).read_text(encoding="utf-8"))

    def vectors(self, name):
        rows = np.fromfile(self.folder / name, dtype="<f4").reshape(-1, DIM + 1)
        self.assertTrue((rows[:, :1].copy().view("<i4") == DIM).all())
        return rows[:, 1:]

    def test_ids_lead_to_the_right_paper(self):
        details = papers.read_lines(self.folder / papers.PAPERS)
        by_link = {f"https://arxiv.org/abs/{item['id']}": item
                   for item in map(json.loads, self.lines)}
        texts = []
        for number, paper in enumerate(details):
            source = by_link[paper["link"]]
            self.assertEqual(paper["id"], number)
            self.assertEqual(paper["title"], " ".join(source["title"].split()))
            texts.append(paper["title"] + ". " + " ".join(source["abstract"].split()))
        self.assertEqual(len(details), 300)
        np.testing.assert_array_equal(self.vectors(papers.VECTORS), MadeUpModel().encode(texts))

    def test_only_wanted_categories_are_kept(self):
        found = list(build_corpus.matching_papers(self.lines, ["cs.LG", "cs.DB"]))
        self.assertEqual(len(found), 420)
        self.assertEqual(len(list(build_corpus.matching_papers(self.lines, ["cs.DB"]))), 20)
        self.assertEqual(list(build_corpus.matching_papers(self.lines, ["cs.L"])), [])
        empty = json.dumps({**record(1), "abstract": " \n"})
        self.assertEqual(list(build_corpus.matching_papers([empty], ["cs.LG"])), [])

    def test_sample_is_repeatable_and_even(self):
        first, seen = build_corpus.random_sample(range(1000), 50, 3)
        self.assertEqual(seen, 1000)
        self.assertEqual(len(set(first)), 50)
        self.assertEqual(first, build_corpus.random_sample(range(1000), 50, 3)[0])
        self.assertNotEqual(first, build_corpus.random_sample(range(1000), 50, 4)[0])
        everything = [x for seed in range(200)
                      for x in build_corpus.random_sample(range(1000), 50, seed)[0]]
        self.assertAlmostEqual(np.mean(everything), 499.5, delta=15)
        lead = [build_corpus.random_sample(range(40), 40, seed)[0][0] for seed in range(200)]
        self.assertGreater(len(set(lead)), 30)

    def test_queries_are_titles_of_papers_left_out(self):
        kept = {paper["title"] for paper in papers.read_lines(self.folder / papers.PAPERS)}
        queries = {row.tobytes() for row in self.vectors(papers.QUERIES)}
        left_out = {MadeUpModel().encode([title])[0].tobytes()
                    for title in (" ".join(json.loads(line)["title"].split())
                                  for line in self.lines) if title not in kept}
        self.assertEqual(len(queries), 50)
        self.assertTrue(queries <= left_out)

    def test_nprobe_is_the_smallest_tried_that_reaches_the_target(self):
        summary = self.summary()
        program = papers.find_program(BUILD_DIR, "vf")
        base = self.vectors(papers.VECTORS)
        queries = self.vectors(papers.QUERIES)
        scores = (queries / np.linalg.norm(queries, axis=1, keepdims=True)
                  @ (base / np.linalg.norm(base, axis=1, keepdims=True)).T)
        truth = [set(row) for row in np.argsort(-scores, axis=1, kind="stable")[:, :10]]
        self.assertEqual(summary["nlist"], 17)
        self.assertEqual(summary["k"], 10)
        reached = {}
        for nprobe in papers.nprobe_values(17):
            found = papers.search(program, self.folder, papers.IVF_INDEX, papers.QUERIES, 10,
                                  nprobe)["results"]
            reached[nprobe] = np.mean([len(true & {paper for paper, _ in ours}) / 10
                                       for true, ours in zip(truth, found)])
        expected = next(nprobe for nprobe, value in reached.items() if value >= 0.95)
        self.assertEqual(summary["nprobe"], expected)
        self.assertAlmostEqual(summary["recall"], reached[expected], delta=0.005)

    def test_recall_counts_shared_papers(self):
        exact = [[(1, 0.9), (2, 0.8)], [(3, 0.7), (4, 0.6)]]
        self.assertEqual(build_corpus.recall(exact, exact), 1.0)
        self.assertEqual(build_corpus.recall([[(2, 0.8), (9, 0.1)], []], exact), 0.25)

    def test_zip_gives_the_same_corpus(self):
        archive = self.root / "arxiv.zip"
        with zipfile.ZipFile(archive, "w") as file:
            file.write(self.snapshot, "arxiv.json")
        folder = self.root / "from_zip"
        run(build_corpus.main, *self.build_arguments(folder, archive))
        for name in (papers.VECTORS, papers.QUERIES, papers.PAPERS, papers.IVF_INDEX):
            self.assertEqual((folder / name).read_bytes(), (self.folder / name).read_bytes())

    def test_problems_are_explained(self):
        missing = self.root / "nothing"
        self.assertIn("was not found", message(
            build_corpus.main, *self.build_arguments(missing, self.root / "no.json")))
        self.assertIn("only 420 papers match", message(
            build_corpus.main, *self.build_arguments(missing, count=400)))
        broken = self.root / "broken.json"
        broken.write_text(self.lines[0] + '{"categories": "cs.LG"\n', encoding="utf-8")
        self.assertIn("line 2 is not a paper", message(
            build_corpus.main, *self.build_arguments(missing, broken)))
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
