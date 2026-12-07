# Computing one inclusive original-pool rank

## Measurement

Measure a local in-memory scan on one selected family from a five-column pool of cached, labeled scores. The common baseline reads the submitted artifact's public width and development error estimate. The scan computes the inclusive count directly. The sorting variant gathers its one selected column into a prepared work buffer, sorts it from scratch and computes an upper bound. One submission bears the full cost of that sort. The pool is resident before each method. The generation of a calibration draw, acquisition of labels, field verification, communication, credential checks, and the application of the trained audit policy lie outside these timers. These numbers do not measure the monetary cost of delaying any release. The raw files contain only development cases or timings.

Each of 128 blocks contains 256 pools sampled with replacement from the corresponding development table, after eight warm-up blocks. Conditional on the pool, its first n positions under iid generation form a uniform position sample by exchangeability. The cutoff is the kth order statistic in each of five fixed published grid scores. The family minimizing the published cost lookup is taken as the submission. All three methods receive the same artifact and original pool; all six method orders are balanced to within one unit per block and shuffled. Results returned by the subroutine are consumed, and equality of scan and sorting ranks is checked on every release. The C++ program also validates edge and threshold tie cases. Each query is timed individually with CLOCK_MONOTONIC_RAW on a pinned logical CPU. The per-query raw wall time contains clock/call overhead. Subtracting fresh-read time on the same release gives the incremental paired latency. This nanosecond-scale estimate has discrete clock increments. A block-timed control repeats the same queries (one clock pair per method per 256 releases) to average overhead and timing quantization. The single-request times and block averages need not match exactly. Machine load, compiler, hardware, layout and cache state affect timing. The block median bands describe dispersion, not independent confidence intervals about a system-wide service latency.

## Results

All entries are incremental to the same artifact-only read, in microseconds. Scan p95 is the 95th percentile of paired single-release differences. “Block mean” is the median over 128 block mean differences.

| Development population | Pool size | Scan median | Scan p95 | Scan block mean | Build, sort and query median | Build, sort and query p95 |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet, ConvNeXt-Base | 160 | 0.030 | 0.060 | 0.039 | 3.545 | 3.755 |
| UCI Bank Marketing | 160 | 0.030 | 0.060 | 0.038 | 3.535 | 3.746 |
| ImageNet, ConvNeXt-Base | 700 | 0.151 | 0.451 | 0.192 | 19.550 | 20.861 |
| UCI Bank Marketing | 700 | 0.151 | 0.421 | 0.181 | 19.038 | 21.489 |

The extra ResNet-152 development table is an instrument check using the preceding five-checkpoint trial's previously released development scores. The two main timings use the bank trial's early chronological development records and the image transfer trial's original ImageNet development cases. No prospective or benchmark holdout outcomes enter a timing run. The raw files also include marginal latency percentiles and 10th–90th percentiles of block medians.

## Reproduction

The included compact inputs are derived from the existing NumPy development score tables. Output JSON records the input and C++ source hashes, host processor, kernel, compiler, selected CPU, per-family query counts and correctness checksum. This study used G++ 14.2.0 with -std=c++17 -O3 -march=native on an AMD EPYC 9V74 processor. Do not run timings for different datasets at the same time if they target the same CPU.

    python run.py inputs/imagenet_convnext.npz imagenet_convnext
    python run.py inputs/bank.npz bank

The original source hash in each saved JSON refers to the dataset's preparation output dev.npz. compact_input_sha256 records the smaller distribution copy used by the commands above. Each raw elapsed_ns array is 128 × 257 × 3. Entries 0..255 within a block are individual observations; row 256 records total time for its subsequent block pass. Columns are fresh, scan, and sort plus search. The only random seed governs timing-query generation, not the processor clock. The output statistics vary on a rerun. Before rerunning, archive a copy of measurements/ to retain the originally reported clock data.
