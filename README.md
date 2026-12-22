# VectorForge

VectorForge finds the most similar items in a large collection by comparing vectors instead of words. It is built from scratch in C++17, without any existing vector search library, for the ACM Student Chapter IITR Winter Open Projects 2026–27.

**AI disclosure:** the code, tests and documentation in this repository are written by Claude, an AI model made by Anthropic, at the direction of Tanmay Jain.

## Status

| Part | State |
| --- | --- |
| Vector storage with unique IDs | Done |
| Euclidean, dot product and cosine metrics | Done |
| Exact (brute-force) Top-K search | Planned |
| k-means and IVF approximate search | Planned |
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

## Code layout

| File | Job |
| --- | --- |
| `src/vector_store` | Holds vectors and their IDs in one continuous array |
| `src/distance` | The three metrics, with one "smaller is closer" rule for searching |
| `tests/` | One test program per part, run by CTest |

## License

[MIT](LICENSE)
