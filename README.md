# VectorForge

VectorForge finds the most similar items in a large collection by comparing vectors instead of words. It is built from scratch in C++17, without any existing vector search library, for the ACM Student Chapter IITR Winter Open Projects 2026–27.

## Status

| Part | State |
| --- | --- |
| Vector storage with unique IDs | Done |
| Euclidean, dot product and cosine metrics | Done |
| Exact (brute-force) Top-K search | Done |
| Reading and writing `.fvecs` and `.ivecs` datasets | Done |
| k-means clustering | Done |
| IVF approximate search | Done |
| Saving and loading, command line tool | Planned |
| Benchmarks | Planned |
| Research paper search | Planned |

## Build and test

You need CMake 3.20 or newer and a C++17 compiler.

```bash
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Options, added to the first command:

- `-DVF_NATIVE=ON` tunes the build for your CPU
- `-DVF_SANITIZE=ON` turns on memory and undefined-behaviour checks (GCC and Clang only)

To compare exact search with the answers supplied with [ANN_SIFT10K](http://corpus-texmex.irisa.fr/), unpack `siftsmall.tar.gz` into `data/` and run the command below. With Visual Studio the program is in `build\Release` instead.

```bash
./build/check_ground_truth data/siftsmall/siftsmall_base.fvecs data/siftsmall/siftsmall_query.fvecs data/siftsmall/siftsmall_groundtruth.ivecs
```

To see how often IVF search finds the true 10 closest vectors as it searches more clusters, run:

```bash
./build/check_ivf_recall data/siftsmall/siftsmall_base.fvecs data/siftsmall/siftsmall_query.fvecs
```

## Code layout

| File | Job |
| --- | --- |
| `src/vector_store` | Holds vectors and their IDs in one continuous array |
| `src/distance` | The three metrics, with one "smaller is closer" rule for searching |
| `src/topk` | Keeps the K closest results in a heap; on equal distance the smaller ID wins |
| `src/flat_index` | Exact search: compares the query with every stored vector |
| `src/kmeans` | Groups vectors around centres: spread-out random start, repeated averaging, repair of empty clusters, optional training sample |
| `src/ivf_index` | Fast search: stores vectors cluster by cluster and compares the query only with the closest clusters |
| `src/input_checks` | The checks on vectors and queries shared by both indexes |
| `src/dataset_io` | Reads and writes `.fvecs` and `.ivecs` files, with an optional limit on vectors read |
| `tests/check_ground_truth.cpp` | Compares exact search with a dataset's supplied answers, run by hand |
| `tests/check_ivf_recall.cpp` | Measures IVF recall, comparisons and time against exact search, run by hand |
| `tests/` | One test program per part, run by CTest |

## License

[MIT](LICENSE)

Debugged and written with the help of Claude.
