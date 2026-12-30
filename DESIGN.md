# VectorForge design

This document explains how VectorForge works, why it was built this way, what each choice costs and where its limits are. The [README](README.md) explains how to build and run it.

**All measurements here use generated data on a shared cloud virtual machine, not a real dataset.** The vectors have 128 dimensions, and each one mixes 16 random numbers and adds a little noise. Unless stated otherwise, there are 100,000 vectors, 1,000 queries that are not in the collection, K = 10, 316 clusters, the Euclidean metric, one thread and a GCC 13.3 Release build.

The machine's speed changed a lot between runs: brute force took between 2.4 and 3.3 ms per query in `generated128.csv` and between 6 and 10 ms in `design_index.csv`. Compare times only within one file, and treat small differences as noise. Recall and the number of vectors compared do not depend on the machine's speed.

| Source | What it holds |
| --- | --- |
| [`generated128.csv`](benchmarks/results/generated128.csv) | IVF against brute force for every size, nlist, nprobe and K |
| [`distance_speed.csv`](benchmarks/results/distance_speed.csv) | The distance code before and after the speed work |
| [`design_index.csv`](benchmarks/results/design_index.csv) | Training sample size, k-means rounds and metrics |
| [`design_code.csv`](benchmarks/results/design_code.csv) | Heap against sorting, and the two memory layouts |

`python benchmarks/run_design_checks.py` produces the last two files again.

## Architecture

```mermaid
flowchart TD
    app["app/ (paper search, Python)"] --> cli["cli/ (vf tool)"]
    bench["benchmarks/"] --> flat
    bench --> ivf
    cli --> io["dataset_io"]
    cli --> ser["serialization"]
    ser --> flat["flat_index (exact)"]
    ser --> ivf["ivf_index (approximate)"]
    flat --> store["vector_store"]
    flat --> topk
    ivf --> kmeans
    ivf --> topk
    flat --> distance
    ivf --> distance
    kmeans --> distance
```

- The library in `src/` does all the work. The command line tool, the benchmarks and the paper search only call it.
- Both indexes use the same distance code and the same Top-K heap, so a benchmark compares the two methods and not two implementations.
- An index never changes after it is built, and a search does not write to it.
- Wrong input throws an exception that says what was wrong. The command line tool turns it into a message and a non-zero exit code.

## Algorithms

### Distances

Search uses one rule for every metric: a smaller number means closer. The number is the squared distance for Euclidean, the negative dot product for dot product, and 1 minus the cosine for cosine. The square root never changes the order, so it is taken only when results are shown.

### Exact search

`FlatIndex` compares the query with every stored vector and keeps the K closest in a heap whose top is the worst result kept. A new vector replaces the top only if it is closer. On equal distance the smaller ID wins, so two correct searches always return the same list.

### Clustering

`kmeans` groups the vectors around centres:

1. The first centre is a random vector. Each later one is picked with a chance proportional to its squared distance from the nearest centre so far. This is the k-means++ start.
2. Every vector joins its closest centre.
3. If a cluster is empty, its centre moves onto the vector that is farthest from its own centre.
4. Every centre moves to the average of its vectors. Steps 2 to 4 repeat until no vector changes cluster, or until the limit of 20 rounds.

### IVF search

Building the index runs k-means once and stores the vectors cluster by cluster. A search then does four things:

1. It compares the query with all `nlist` centres.
2. It picks the `nprobe` closest clusters that are not empty.
3. It compares the query with every vector in those clusters.
4. It returns the K closest vectors, found with the same heap as exact search.

IVF misses a true neighbour when that neighbour lies in a cluster that was not searched. With `nprobe` equal to `nlist` nothing is skipped, and the tests check that the results then equal exact search for all three metrics.

## Design decisions

### IVF as the fast method

IVF has one clear accuracy setting, `nprobe`, and it can be checked exactly by searching every cluster. It also adds little memory: at 100,000 vectors, 316 centres and their boundaries add 0.3% to the vectors and IDs. HNSW, a graph method, was not built or measured.

With 1,265 clusters and nprobe 64, IVF was 11.2 times faster than brute force at a Recall@10 of 0.956.

### A heap instead of sorting

Only K results matter, so sorting all N distances wastes work. The table shows the time to pick the K closest of 100,000 distances that were already computed.

| K | Heap | Full sort | Times faster |
| --- | --- | --- | --- |
| 10 | 0.39 ms | 12.08 ms | 31 |
| 100 | 0.45 ms | 12.02 ms | 27 |

### Vectors stored in cluster order

A search reads each cluster as one continuous stretch of memory. The alternative keeps the vectors in input order and jumps to each one through its ID. Both ways compare exactly the same vectors.

| nprobe | Cluster order | Input order | Times faster |
| --- | --- | --- | --- |
| 8 | 0.22 ms | 0.79 ms | 3.5 |
| 32 | 0.88 ms | 2.70 ms | 3.1 |

The index keeps only the reordered copy, so this speed costs no extra memory after the build.

### Eight running totals in the distance code

A loop with a single total must add in a fixed order, which stops the compiler from handling several numbers at once. Eight separate totals remove that limit without any compiler-specific code. For 128 dimensions and 1,000 vectors, squared Euclidean became 2.5 times faster with GCC and 3.7 times faster with Clang. With 100,000 vectors the gain was 1.6 and 1.5 times, most likely because the CPU then waits for memory.

### Choosing nlist and nprobe

Neither setting has a default, because the right values depend on the data. The table shows, for each nlist measured, the smallest nprobe that reached a Recall@10 of 0.95.

| nlist | nprobe | Recall@10 | Speedup | Build time |
| --- | --- | --- | --- | --- |
| 158 | 32 | 0.990 | 2.5 times | 8.2 s |
| 316 | 32 | 0.964 | 7.1 times | 16.1 s |
| 632 | 64 | 0.983 | 8.8 times | 34.2 s |
| 1,265 | 64 | 0.956 | 11.2 times | 65.3 s |

The square root of N, here 316, is a fair first try. More clusters gave faster searches at this recall, but the build took longer.

### Training on a sample

k-means can learn the centres from a random sample and then assign every vector once. The table uses nprobe 32.

| Vectors used to learn | Recall@10 | Vectors compared | Build time |
| --- | --- | --- | --- |
| 50 per cluster | 0.960 | 10,397 | 4.5 s |
| 100 per cluster | 0.967 | 10,297 | 4.8 s |
| 200 per cluster | 0.963 | 10,217 | 8.5 s |
| All 100,000 | 0.964 | 10,171 | 19.5 s |

A sample of 100 vectors per cluster lost no recall here and built about four times faster. The same full build took between 13.2 and 19.5 seconds in this file, so the exact gain is uncertain. Sampling stays off by default, because real data may be less even than this generated data. Use `--train` to turn it on.

### At most 20 rounds

| Most rounds | Recall@10 at nprobe 32 | Vectors compared | Build time |
| --- | --- | --- | --- |
| 1 | 0.960 | 11,493 | 4.3 s |
| 5 | 0.957 | 10,196 | 6.1 s |
| 10 | 0.961 | 10,178 | 8.5 s |
| 20 | 0.964 | 10,171 | 17.3 s |
| 40 | 0.962 | 10,186 | 36.6 s |

More than 20 rounds brought no gain. After a single round the clusters were less even, so a search compared about 13% more vectors. Even 5 or 10 rounds would do for this data, and `--rounds` sets the limit.

### Cosine through vectors of length 1

For vectors of length 1, ordering by Euclidean distance and ordering by cosine give the same result. The IVF index therefore scales stored vectors and queries to length 1, and k-means needs no change. At nprobe 32, cosine reached a Recall@10 of 0.974.

### Dot product with Euclidean clusters

A long vector can have a large dot product with a query that lies far away from it, so its cluster may be skipped. Clusters are still made and ranked by Euclidean distance, which keeps one k-means for all metrics but costs recall:

| Metric | nprobe 4 | nprobe 16 | nprobe 32 | nprobe 64 |
| --- | --- | --- | --- | --- |
| Euclidean | 0.552 | 0.871 | 0.964 | 0.995 |
| Cosine | 0.574 | 0.890 | 0.974 | 0.998 |
| Dot product | 0.382 | 0.726 | 0.875 | 0.962 |

### Decisions made without a speed measurement

These choices are about correctness or clarity, and no comparison was measured for them.

- **k-means++ start:** it spreads the starting centres out. A plain random start was not compared.
- **64-bit sums in k-means and cosine:** adding thousands of 32-bit numbers loses precision, and squaring very large ones overflows.
- **Fixed seed and own random picks:** the code uses the raw output of `std::mt19937_64`, because the standard distributions can differ between compilers.
- **Fewer than K results:** if the searched clusters hold only 6 vectors and K is 10, the search returns 6. The meaning of `nprobe` stays exact.
- **Index files:** fields are written one by one in little-endian order, so the file does not depend on the compiler. The size promised by the header is checked against the real file before memory is reserved. The index is written to a temporary file and then renamed, so a failed save leaves the old index in place.
- **Python calls the command line tool:** the paper search needs no binding library, and all searching stays in C++.

## Index file format

All numbers are little-endian. The header takes 40 bytes.

| Order | Field | Size |
| --- | --- | --- |
| 1 | Marker `VFIX` | 4 bytes |
| 2 | Format version, now 1 | 4 bytes |
| 3 | Index type: 1 for flat, 2 for IVF | 4 bytes |
| 4 | Metric: 1 Euclidean, 2 dot product, 3 cosine | 4 bytes |
| 5 | Dimension, vector count and nlist | 8 bytes each |
| 6 | IDs | 8 bytes each |
| 7 | Vectors | 4 bytes per value |
| 8 | Centres (IVF only) | 4 bytes per value |
| 9 | Cluster boundaries (IVF only) | nlist + 1 values of 8 bytes |

## Complexity

N is the number of vectors, D the dimension, L the number of clusters (nlist), P the clusters searched (nprobe), C the vectors in those clusters and R the number of k-means rounds.

| Operation | Time | Extra memory |
| --- | --- | --- |
| One distance | O(D) | O(1) |
| Insert a batch of M vectors | O(M·D + M log M) on average | O(M) |
| Exact search | O(N·D + N log K) at worst | O(K) |
| k-means start | O(N·L·D) | O(N + L·D) |
| k-means rounds | O(R·N·L·D) | O(N + L·D) |
| k-means rounds on a sample of S | O(R·S·L·D), then O(N·L·D) once | O(N + S·D + L·D) |
| IVF search | O(L·D + L log P + C·D + C log K) at worst | O(D + P + K) |
| Save or load | O(N·D), plus O(N log N) for the ID check when loading | O(N·D) when loading |

- Repairing an empty cluster costs O(N·D) each time and is rare, so the table leaves it out.
- If all clusters had the same size, C would be P·N/L. Real clusters are uneven: with 316 clusters and nprobe 32, equal clusters would give 10,127 vectors, and 10,171 were compared.
- An IVF index stores N·(4D + 8) bytes for vectors and IDs, L·4D for centres and 8·(L + 1) for boundaries. For 100,000 vectors and 316 clusters that is 52,164,328 bytes.
- While an IVF index is being built, the vectors are held twice for a short time.

## Requirements

| ID | Requirement | Code | Checked by |
| --- | --- | --- | --- |
| FR1 | Vectors with unique IDs and any dimension | `src/vector_store` | `test_vector_store` |
| FR2 | Cosine, Euclidean and dot product | `src/distance` | `test_distance` |
| FR3 | Brute-force search | `src/flat_index` | `test_flat_index`, `check_ground_truth` |
| FR4 | An approximate search algorithm | `src/kmeans`, `src/ivf_index` | `test_kmeans`, `test_ivf_index` |
| FR5 | Configurable Top-K | `src/topk` | `test_topk`, `test_flat_index` |
| FR6 | Bulk insertion and index construction | `src/vector_store`, `src/ivf_index` | `test_vector_store`, `test_ivf_index` |
| FR7 | Saving and loading | `src/serialization` | `test_serialization` |
| FR8 | An interface | `cli/` | `test_cli` |
| FR9 | Benchmark against brute force | `benchmarks/` | `test_benchmark`, `test_design_checks` |
| FR10 | A practical application | `app/` | `test_app`, with made-up papers and vectors |

## Limitations

- **No real dataset has been measured yet.** ANN_SIFT and the arXiv papers could not be downloaded on the development machine. Recall on real data can differ from the figures above.
- **Dot product recall is lower** than for the other metrics at the same nprobe.
- **Cosine search is slower than it needs to be.** At nprobe 32 it took 2.06 ms, against 0.59 ms for Euclidean. The stored vectors already have length 1, yet each comparison works out both lengths again. A plain dot product would avoid this.
- **IVF does not help small collections much.** With 1,000 vectors and 32 clusters it was 1.5 times faster at a Recall@10 of 0.978, and it was slower than brute force when every cluster was searched.
- **An index cannot be changed.** Adding or removing vectors means building it again.
- **Everything runs on one thread and in memory.** The whole index must fit in memory.
- **Fewer than K results are possible** when the searched clusters are small.
- **Index files have no checksum.** A changed value that is still an ordinary number is not noticed.
- **The paper search starts `vf` for every search**, so the index is loaded from disk each time. The times it shows leave this out.
- **Windows builds have not been tested** on the development machine.

Good next steps are searching several queries at once on different CPU cores, a faster cosine comparison, and HNSW on the same plots.
