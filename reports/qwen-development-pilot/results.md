# KernelRelay development pilot results

Selected phases: development. Unique included runs: 32.
Planned coverage: 4 tasks × 1 independent runs per condition.

NA denotes unavailable measurements, an unrun condition, or no attained target; it is never an imputed zero.
Correctness and target attainment use all included runs, including failures. Speedup is the geometric mean over valid runs only. Cost-to-target medians are conditional on attainment.

**Development pilot only. These measurements support engineering and study design; they are not the formal paper experiments.**

One run per task and condition: these results do not estimate run-to-run variability or establish statistical significance.

The reference is a target-contract-compatible standalone CUDA baseline: a deterministic stride/layout adaptation of Astra-derived examples. It is not a PyTorch or production SGLang baseline. These results do not establish an advantage over those systems. See [CONTRACT.md](../../tasks/CONTRACT.md).

Common performance target: **1.10× speedup** over that reference.

A correct-and-faster edit requires a latency reduction greater than **2%** from its parent. This is an operational pilot threshold, not a statistical significance criterion. Given observed timing drift, near-threshold changes do not establish stable gains.

Model: kernelrelay-qwen3-coder-q4km.

Configured limits: 3 generated candidates; 60000 tokens (soft_between_call_threshold); 600.0 search seconds (soft_between_operations_threshold). Actual usage is reported below; these are not claims of equal consumed resources.

Runs exceeding a soft token/time threshold: 13/32. Elapsed time includes final validation; the configured search-time threshold excludes it.

## E1: Reuse and complete adaptation cost

| Variant | Runs / planned | Correct | Speedup (valid) | Target reached | Mean tokens | Mean time (s) | Mean compile requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 4 / 4 | 1/4 | 0.02 | 0/4 | 43112 | 107.78 | 3.00 |
| M1 | 4 / 4 | 3/4 | 1.17 | 2/4 | 51991 | 96.97 | 3.75 |
| M2 | 4 / 4 | 4/4 | 1.12 | 2/4 | 64090 | 79.99 | 3.00 |

| Variant | Correct-and-faster edits | Mean exact repeated ineffective patches | Median tokens to target | Median seconds to target | Median attempts to target |
|---|---:|---:|---:|---:|---:|
| M0 | 0.00% | 0.00 | NA | NA | NA |
| M1 | 9.09% | 0.00 | 10979 | 29.54 | 1.00 |
| M2 | 22.22% | 0.00 | 28414 | 49.73 | 1.50 |

Compile requests count logical candidate/source requests. Actual compiler invocations, cache hits and compiler time are separate fields in `summary.csv` when supplied. Exact repeated ineffective patches require the same action plus parent and child code hashes; this does not count semantically similar failed strategies. E1 and shared-seed E2/E3 have different cost scopes and are not pooled.

## E2: Experience retrieval quality

| Variant | Runs / planned | Correct | Speedup (valid) | Target reached | Mean tokens | Mean time (s) | Mean compile requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 4 / 4 | 4/4 | 1.15 | 2/4 | 50670 | 102.59 | 3.00 |
| M2-random | 4 / 4 | 4/4 | 1.11 | 2/4 | 64569 | 73.89 | 2.00 |
| M2 | 4 / 4 | 4/4 | 1.14 | 2/4 | 62593 | 88.26 | 2.00 |

| Variant | Correct-and-faster edits | Mean exact repeated ineffective patches | Median tokens to target | Median seconds to target | Median attempts to target |
|---|---:|---:|---:|---:|---:|
| M1 | 25.00% | 0.00 | 35194 | 62.68 | 2.00 |
| M2-random | 22.22% | 0.00 | 16600 | 33.45 | 1.00 |
| M2 | 37.50% | 0.00 | 29928 | 52.20 | 1.50 |

Compile requests count logical candidate/source requests. Actual compiler invocations, cache hits and compiler time are separate fields in `summary.csv` when supplied. Exact repeated ineffective patches require the same action plus parent and child code hashes; this does not count semantically similar failed strategies. E1 and shared-seed E2/E3 have different cost scopes and are not pooled.

## E3: Specialized collaboration

| Variant | Runs / planned | Correct | Speedup (valid) | Target reached | Mean tokens | Mean time (s) | Mean compile requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 4 / 4 | 4/4 | 1.15 | 2/4 | 50670 | 102.59 | 3.00 |
| S1 | 4 / 4 | 4/4 | 1.29 | 4/4 | 13935 | 61.25 | 3.00 |
| M2 | 4 / 4 | 4/4 | 1.14 | 2/4 | 62593 | 88.26 | 2.00 |
| S2 | 4 / 4 | 4/4 | 1.14 | 2/4 | 22113 | 67.09 | 3.00 |

| Variant | Correct-and-faster edits | Mean exact repeated ineffective patches | Median tokens to target | Median seconds to target | Median attempts to target |
|---|---:|---:|---:|---:|---:|
| M1 | 25.00% | 0.00 | 35194 | 62.68 | 2.00 |
| S1 | 16.67% | 0.00 | 7748 | 28.45 | 2.00 |
| M2 | 37.50% | 0.00 | 29928 | 52.20 | 1.50 |
| S2 | 25.00% | 0.00 | 15888 | 52.34 | 2.50 |

Compile requests count logical candidate/source requests. Actual compiler invocations, cache hits and compiler time are separate fields in `summary.csv` when supplied. Exact repeated ineffective patches require the same action plus parent and child code hashes; this does not count semantically similar failed strategies. E1 and shared-seed E2/E3 have different cost scopes and are not pooled.

## Historical bank construction

These are separate measured source-task costs, counted once rather than once per target. Aggregate elapsed time sums source runs; it is not a wall-clock batch duration. The table is a cost ledger, not a pooled comparison of source-task speedups.

| Source runs observed / planned | Bank records | Tokens | Known token subtotal | Aggregate elapsed (s) | Generated candidates | Recorded compile counter |
|---:|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 12 | 203299 | 203299 | 508.36 | 12 | 70 |

Source model(s): kernelrelay-qwen3-coder-q4km.
Source run statuses: complete=4.

Source construction spans multiple recorded protocol revisions. These development costs are retained with their provenance; no uniform-protocol source performance claim is made.

The source compile counter includes legacy accounting and is shown as recorded. It is not directly comparable to the target tables' logical compile-request metric.


The separate offline extension contains 85 records (73 unmeasured expert priors plus 12 measured records). It was not used in this target cohort. These pilot results do not evaluate the extension.

## Setup interruptions outside agent search

These recorded attempts stopped before search, with zero model calls and zero model tokens. They are separate from agent failures and are not extra task observations. Unrecorded setup duration remains unknown; it is not imputed as zero.

| Setup attempt | Replacement run | Replacement observed | Reason |
|---|---|---|---|
| study-controlled-silu_shape-S1-r0-setup-attempt0 | study-controlled-silu_shape-S1-r0-retry1 | True | scp timeout copying optional profile.log during common reference setup, before run configuration or search began |


## Individual runs

| Run | Experiments | Task | Variant | Repeat | Status | Correct | Speedup | Tokens | Time (s) |
|---|---|---|---|---:|---|---|---:|---:|---:|
| study-E1-rms_shape-M0-r0 | E1 | rms_shape | M0 | 0 | no_valid_candidate | False | NA | 51920 | 242.79 |
| study-E1-rms_shape-M1-r0 | E1 | rms_shape | M1 | 0 | complete | True | 1.00 | 61278 | 123.88 |
| study-E1-rms_shape-M2-r0 | E1 | rms_shape | M2 | 0 | complete | True | 1.00 | 61859 | 73.35 |
| study-E1-rms_strided-M0-r0 | E1 | rms_strided | M0 | 0 | complete | True | 0.02 | 47633 | 98.81 |
| study-E1-rms_strided-M1-r0 | E1 | rms_strided | M1 | 0 | no_valid_candidate | False | NA | 41799 | 60.35 |
| study-E1-rms_strided-M2-r0 | E1 | rms_strided | M2 | 0 | complete | True | 0.93 | 63620 | 68.60 |
| study-E1-silu_interleaved-M0-r0 | E1 | silu_interleaved | M0 | 0 | no_valid_candidate | False | NA | 34047 | 43.26 |
| study-E1-silu_interleaved-M1-r0 | E1 | silu_interleaved | M1 | 0 | complete | True | 1.21 | 50166 | 72.52 |
| study-E1-silu_interleaved-M2-r0 | E1 | silu_interleaved | M2 | 0 | complete | True | 1.20 | 67421 | 74.14 |
| study-E1-silu_shape-M0-r0 | E1 | silu_shape | M0 | 0 | no_valid_candidate | False | NA | 38848 | 46.26 |
| study-E1-silu_shape-M1-r0 | E1 | silu_shape | M1 | 0 | complete | True | 1.31 | 54722 | 131.14 |
| study-E1-silu_shape-M2-r0 | E1 | silu_shape | M2 | 0 | complete | True | 1.38 | 63458 | 103.86 |
| study-controlled-rms_shape-M1-r0 | E2, E3 | rms_shape | M1 | 0 | complete | True | 1.24 | 53819 | 86.12 |
| study-controlled-rms_shape-M2-r0 | E2, E3 | rms_shape | M2 | 0 | complete | True | 1.00 | 61454 | 71.93 |
| study-controlled-rms_shape-M2-random-r0 | E2 | rms_shape | M2-random | 0 | complete | True | 1.00 | 67782 | 72.51 |
| study-controlled-rms_shape-S1-r0 | E3 | rms_shape | S1 | 0 | complete | True | 1.13 | 15580 | 77.67 |
| study-controlled-rms_shape-S2-r0 | E3 | rms_shape | S2 | 0 | complete | True | 1.00 | 25880 | 70.71 |
| study-controlled-rms_strided-M1-r0 | E2, E3 | rms_strided | M1 | 0 | complete | True | 1.00 | 46575 | 61.20 |
| study-controlled-rms_strided-M2-r0 | E2, E3 | rms_strided | M2 | 0 | complete | True | 1.00 | 63040 | 65.84 |
| study-controlled-rms_strided-M2-random-r0 | E2 | rms_strided | M2-random | 0 | complete | True | 1.00 | 67714 | 62.88 |
| study-controlled-rms_strided-S1-r0 | E3 | rms_strided | S1 | 0 | complete | True | 1.40 | 15230 | 58.97 |
| study-controlled-rms_strided-S2-r0 | E3 | rms_strided | S2 | 0 | complete | True | 1.00 | 24059 | 55.04 |
| study-controlled-silu_interleaved-M1-r0 | E2, E3 | silu_interleaved | M1 | 0 | complete | True | 1.00 | 48353 | 155.78 |
| study-controlled-silu_interleaved-M2-r0 | E2, E3 | silu_interleaved | M2 | 0 | complete | True | 1.20 | 63322 | 103.30 |
| study-controlled-silu_interleaved-M2-random-r0 | E2 | silu_interleaved | M2-random | 0 | complete | True | 1.20 | 61344 | 72.48 |
| study-controlled-silu_interleaved-S1-r0 | E3 | silu_interleaved | S1 | 0 | complete | True | 1.20 | 12331 | 49.79 |
| study-controlled-silu_interleaved-S2-r0 | E3 | silu_interleaved | S2 | 0 | complete | True | 1.20 | 18927 | 60.02 |
| study-controlled-silu_shape-M1-r0 | E2, E3 | silu_shape | M1 | 0 | complete | True | 1.40 | 53933 | 107.24 |
| study-controlled-silu_shape-M2-r0 | E2, E3 | silu_shape | M2 | 0 | complete | True | 1.39 | 62556 | 111.99 |
| study-controlled-silu_shape-M2-random-r0 | E2 | silu_shape | M2-random | 0 | complete | True | 1.26 | 61437 | 87.67 |
| study-controlled-silu_shape-S1-r0-retry1 | E3 | silu_shape | S1 | 0 | complete | True | 1.43 | 12599 | 58.57 |
| study-controlled-silu_shape-S2-r0 | E3 | silu_shape | S2 | 0 | complete | True | 1.42 | 19585 | 82.58 |

Input provenance is recorded in `report_manifest.json`. Shared E2/E3 observations retain one run ID and are not independent evidence counted twice.
