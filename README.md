# VectorForge

VectorForge finds the most similar items in a large collection by comparing vectors instead of words. It is built from scratch in C++17, without any existing vector search library, for the ACM Student Chapter IITR Winter Open Projects 2026–27.

On 100,000 generated vectors of 128 dimensions, it was 11.2 times faster than comparing every vector, and it still found 95.6% of the true 10 closest ones. [Benchmarks](#benchmarks) has the details, and [DESIGN.md](DESIGN.md) explains how it works and why.

## Demo video

The link will be added here.

## Status

| Part | State |
| --- | --- |
| Vector storage with unique IDs | Done |
| Euclidean, dot product and cosine metrics | Done |
| Exact (brute-force) Top-K search | Done |
| Reading and writing `.fvecs` and `.ivecs` datasets | Done |
| k-means clustering | Done |
| IVF approximate search | Done |
| Saving and loading indexes | Done |
| Command line tool | Done |
| Faster distance code | Done |
| Benchmarks and plots | Done on generated data; SIFT still to run |
| Research paper search | Coded and tested with made-up vectors; real arXiv papers still to run |
| Design document | Done |
| Demo video | Still to record |

## Build and test

You need CMake 3.20 or newer and a C++17 compiler. The benchmark scripts also need Python with NumPy and matplotlib: `python -m pip install numpy matplotlib`.

```bash
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Options, added to the first command:

- `-DVF_NATIVE=ON` tunes the build for your CPU
- `-DVF_SANITIZE=ON` turns on memory and undefined-behaviour checks (GCC and Clang only)

## Try it

The build makes a program called `vf`, which builds an index once, saves it, and searches it as often as you like. With Visual Studio, write `build\Release\vf.exe` instead of `./build/vf`.

This first command measures a small collection and leaves its generated vectors in `data/generated/`, so you need no download:

```bash
python benchmarks/run_benchmarks.py --sizes 10000 --query-limit 100 --k 10 --output data/quick.csv
```

Build an index with 100 clusters:

```bash
./build/vf build --input data/generated/base_10000_seed42.fvecs --output data/quick.vfidx --type ivf --metric euclidean --nlist 100
```

```text
read 10000 vectors of dimension 128
built the ivf index in 419.158 ms
saved data/quick.vfidx (5252048 bytes)
```

Look at it:

```bash
./build/vf info --index data/quick.vfidx
```

```text
type:       ivf
metric:     euclidean
dimension:  128
vectors:    10000
clusters:   100 (0 empty)
vectors per cluster: smallest 69, average 100, largest 130
file size:  5252048 bytes
```

Find the 5 closest vectors for the first query, searching 16 of the 100 clusters:

```bash
./build/vf search --index data/quick.vfidx --queries data/generated/query_100_seed42.fvecs --k 5 --nprobe 16 --limit 1
```

```text
   query    rank          id        distance
       0       1        2782      6.99696732
       0       2        7467      7.49301481
       0       3        7945      7.52585411
       0       4        3284      7.90124941
       0       5        8280        8.031703
1 queries, 0.099388 ms and 1581 of 10000 vectors compared per query on average
```

An exact index gives the true answer to compare with:

```bash
./build/vf build --input data/generated/base_10000_seed42.fvecs --output data/quick_flat.vfidx --type flat --metric euclidean
./build/vf search --index data/quick_flat.vfidx --queries data/generated/query_100_seed42.fvecs --k 5 --limit 1
```

```text
   query    rank          id        distance
       0       1        2782      6.99696732
       0       2        3693      7.43900585
       0       3        7467      7.49301481
       0       4        7945      7.52585411
       0       5        3284      7.90124941
1 queries, 0.576106 ms and 10000 of 10000 vectors compared per query on average
```

Here IVF compared far fewer vectors but missed one true neighbour, number 3693. A higher `--nprobe` finds more of them and takes longer. The outputs above come from the cloud machine used for development, so your times will differ.

- `--type flat` makes an exact index, which needs no `--nlist` or `--nprobe`
- `--metric` is `euclidean`, `dot` or `cosine`
- `--train` and `--rounds` make building an IVF index faster; [DESIGN.md](DESIGN.md#training-on-a-sample) shows their effect
- Vectors get the IDs 0, 1, 2, … in the order they have in the input file
- `vf help` lists every option
- The exit code is 0 on success, 1 if something failed and 2 if the options were wrong

## Check it on SIFT data

To compare exact search with the answers supplied with [ANN_SIFT10K](http://corpus-texmex.irisa.fr/), unpack `siftsmall.tar.gz` into `data/` and run the command below. With Visual Studio the program is in `build\Release` instead.

```bash
./build/check_ground_truth data/siftsmall/siftsmall_base.fvecs data/siftsmall/siftsmall_query.fvecs data/siftsmall/siftsmall_groundtruth.ivecs
```

To see how often IVF search finds the true 10 closest vectors as it searches more clusters, run:

```bash
./build/check_ivf_recall data/siftsmall/siftsmall_base.fvecs data/siftsmall/siftsmall_query.fvecs
```

## Research paper search

Type a question and get arXiv papers about it, even when they use different words. **This has only been tested with made-up papers and vectors so far**, because the machine used for development could not download the real ones.

1. Build the project, then install the Python packages: `python -m pip install -r app/requirements.txt`
2. Download the [arXiv dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) from Kaggle as a `.zip` file and put it in `data/`.
3. Prepare the papers once. Change the file name if yours is different:

```bash
python app/build_corpus.py --input data/archive.zip
```

This picks 20,000 random papers about machine learning, databases, language, vision and information retrieval. It turns each title and abstract into 384 numbers with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), which is downloaded on first use, and saves a cosine IVF index and an exact index in `data/papers/`. The titles of 1,000 other papers then serve as test queries: the script tries 1, 2, 4, … clusters and keeps the smallest number that reaches a Recall@10 of 0.95.

4. Ask questions:

```bash
python app/search_papers.py "How can a neural network explain its own decisions?"
python app/search_papers.py
python app/search_papers.py --file app/example_questions.txt
```

The second command lets you type one question after another, and the third asks ten prepared questions. Each answer lists titles, similarity scores and links. Below them, IVF and brute force appear side by side with their search times, the papers they compared and how many results agree. The times leave out loading the index and turning the question into a vector.

## Benchmarks

**These results use generated data on a cloud virtual machine, not a real dataset.** The generator makes 128-dimension vectors by mixing 16 random numbers and adding a little noise. Queries come from the same generator but are never in the collection. Every search runs on one thread in a plain Release build (GCC 13.3), and both methods use the same distance code.

With 100,000 vectors and K = 10, brute force takes 2.4 to 3.3 ms per query on average, depending on the run:

| nlist | nprobe | Recall@10 | IVF mean | Speedup | Vectors compared | Build time |
| --- | --- | --- | --- | --- | --- | --- |
| 316 | 32 | 0.964 | 0.351 ms | 7.1 times | 10,171 | 16.1 s |
| 632 | 64 | 0.983 | 0.372 ms | 8.8 times | 10,248 | 34.2 s |
| 1,265 | 64 | 0.956 | 0.216 ms | 11.2 times | 5,226 | 65.3 s |
| 1,265 | 128 | 0.993 | 0.390 ms | 6.2 times | 10,461 | 65.3 s |

Each speedup compares with brute force timed in the same run. The machine is shared, so other work on it moves the times; recall and vectors compared do not depend on the machine's speed. All 306 measurements are in [`generated128.csv`](benchmarks/results/generated128.csv).

![Recall against latency](benchmarks/results/generated128/recall_vs_latency.png)

Recall rises quickly at first, and the last few percent cost the most time.

![Recall against clusters searched](benchmarks/results/generated128/recall_vs_nprobe.png)

An index with more, smaller clusters must search more of them to reach the same recall.

![Latency against collection size](benchmarks/results/generated128/latency_vs_size.png)

IVF gains little at 1,000 vectors (1.5 times faster), because comparing the query with the centres costs time too, and gains more as the collection grows.

![Build time against number of clusters](benchmarks/results/generated128/build_time_vs_nlist.png)

Build time grows with both the number of vectors and the number of clusters.

![Memory against number of clusters](benchmarks/results/generated128/memory_vs_nlist.png)

At 100,000 vectors, the centres and boundaries add at most 1.3% to the memory of the vectors and IDs. This counts the arrays themselves; the exact index also keeps a lookup table from ID to position, which is not included.

### Faster distance code

The distance loops keep eight running totals instead of one, so the compiler can use instructions that handle several numbers at once. Times for one squared Euclidean distance with 128 dimensions:

| Build | Vectors | Before | After | Times faster |
| --- | --- | --- | --- | --- |
| GCC 13.3 | 1,000 | 74.4 ns | 29.4 ns | 2.5 |
| GCC 13.3 | 100,000 | 82.2 ns | 52.7 ns | 1.6 |
| Clang 18.1 | 1,000 | 63.0 ns | 17.0 ns | 3.7 |
| Clang 18.1 | 100,000 | 101.8 ns | 68.8 ns | 1.5 |

The gain is smaller at 100,000 vectors, most likely because the CPU then waits for memory. Dot product, cosine, 384 dimensions and `VF_NATIVE` builds are in [`distance_speed.csv`](benchmarks/results/distance_speed.csv). Cosine gains least, because it adds in double precision.

### Run them yourself

With a Release build in `build/`, the first command repeats the measurements above, and the second draws every plot from the CSV file:

```bash
python benchmarks/run_benchmarks.py
python benchmarks/plot_results.py
```

To measure [ANN_SIFT1M](http://corpus-texmex.irisa.fr/) instead, unpack `sift.tar.gz` into `data/` and run:

```bash
python benchmarks/run_benchmarks.py --base data/sift/sift_base.fvecs --queries data/sift/sift_query.fvecs --dataset sift1m
python benchmarks/plot_results.py benchmarks/results/sift1m.csv
```

To measure the paper vectors from `app/build_corpus.py`:

```bash
python benchmarks/run_benchmarks.py --base data/papers/papers.fvecs --queries data/papers/queries.fvecs --dataset papers --metric cosine --sizes 1000 5000 20000 --query-limit 200
python benchmarks/plot_results.py benchmarks/results/papers.csv
```

To repeat the measurements behind the choices in DESIGN.md, which takes about 20 minutes:

```bash
python benchmarks/run_design_checks.py
```

To measure the distance code before and after:

```bash
python benchmarks/run_benchmarks.py --distance build
```

Each query is timed in five rounds, with IVF and brute force taking turns, and its middle time counts. The 99th percentile in the CSV therefore shows slow queries, not random interruptions.

## Code layout

| File | Job |
| --- | --- |
| `DESIGN.md` | Architecture, algorithms, decisions with their measurements, complexity and limitations |
| `src/vector_store` | Holds vectors and their IDs in one continuous array |
| `src/distance` | The three metrics, with one "smaller is closer" rule for searching |
| `src/topk` | Keeps the K closest results in a heap; on equal distance the smaller ID wins |
| `src/flat_index` | Exact search: compares the query with every stored vector |
| `src/kmeans` | Groups vectors around centres: spread-out random start, repeated averaging, repair of empty clusters, optional training sample |
| `src/ivf_index` | Fast search: stores vectors cluster by cluster and compares the query only with the closest clusters |
| `src/input_checks` | The checks on vectors and queries shared by both indexes |
| `src/serialization` | Saves an index to a file and loads it back, refusing damaged files |
| `src/bytes.h` | Turns numbers into little-endian bytes and back, shared by both file formats |
| `src/dataset_io` | Reads and writes `.fvecs` and `.ivecs` files, with an optional limit on vectors read |
| `cli/` | The `vf` tool: reads options, calls the library, prints results |
| `benchmarks/bench_main.cpp`, `benchmarks/benchmark` | Compares IVF with brute force and prints one CSV row per configuration |
| `benchmarks/bench_distance.cpp`, `benchmarks/plain_distance` | Times the distance code against the original one-total version |
| `benchmarks/bench_design.cpp`, `benchmarks/design_checks` | Times the Top-K heap against sorting, and cluster order against input order |
| `benchmarks/run_benchmarks.py` | Runs every configuration and saves the CSV file with the machine and settings |
| `benchmarks/run_design_checks.py` | Measures the choices explained in `DESIGN.md` |
| `benchmarks/plot_results.py` | Draws every plot from the CSV file |
| `benchmarks/results/` | Measurements and plots |
| `app/build_corpus.py` | Picks papers, turns them into vectors, builds both indexes and chooses how many clusters to search |
| `app/search_papers.py` | Answers questions and compares IVF with brute force |
| `app/papers.py` | What both app programs share: file names, the text model and calling `vf` |
| `tests/check_ground_truth.cpp` | Compares exact search with a dataset's supplied answers, run by hand |
| `tests/check_ivf_recall.cpp` | Measures IVF recall, comparisons and time against exact search, run by hand |
| `tests/` | One test program per part, run by CTest; `test_app.py` runs only if Python and NumPy are installed |

## License

[MIT](LICENSE)

Debugged and written with the help of Claude.
