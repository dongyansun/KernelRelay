# Astra-aligned local Qwen pilot

Completed target runs: **6/6**. Five requested optimization rounds per run.

This is an adapted local-Qwen/A6000 prototype, not an exact reproduction of Astra's o4-mini/H100 results. Both methods use Astra-style specialization and the same qualified v1 seed. Relay receives source-only best code as context for a first-round adaptation, which consumes a generated-candidate round. The comparison jointly changes code-reuse context and source experience; it does not isolate experience or multi-agent collaboration.

Retrieval uses contract/code features and actual source outcomes. No NCU counters are collected, so the current hardware bottleneck remains unknown; this is not a test of the full proposed bottleneck-guided Retrieval 2 mechanism.

The trusted correctness suite is fixed across arms. RMS requires both in-place input and residual outputs; SiLU uses FP16 concatenated input and includes independent-row-gate held-out validation; merge uses FP16 values, FP32 log2 scores, and preallocated outputs on both sides.

Final latency is the median of three paired repetitions' per-repetition means (20 warmups and 100 CUDA-event samples per repetition). Speedup is reference latency / selected-kernel latency. It measures the declared full extension/API call scope, not end-to-end serving. Qualification establishes the exact pinned SGL reference; the reference name remains explicit.

One run per condition does not estimate run-to-run uncertainty. Failed completed runs remain visible. Missing/unqualified measurements are NA, never zero. Tokens and elapsed costs are retained only as secondary raw accounting in `runs.json`.

| Kernel | Method | Repeat | Rounds completed/requested | Status | Correct | Reference | Baseline µs | Selected µs | Speedup |
|---|---|---:|---:|---|---|---|---:|---:|---:|
| rms | astra_style | 0 | 5/5 | complete | pass | SGLang sgl_kernel; contract=sgl_full; merge_outputs=preallocated | 203.104 | 307.970 | 0.659 |
| rms | relay | 0 | 5/5 | complete | pass | SGLang sgl_kernel; contract=sgl_full; merge_outputs=preallocated | 203.180 | 301.550 | 0.674 |
| silu | astra_style | 0 | 5/5 | complete | pass | SGLang sgl_kernel; contract=sgl_full; merge_outputs=preallocated | 20.674 | 19.171 | 1.078 |
| silu | relay | 0 | 5/5 | complete | pass | SGLang sgl_kernel; contract=sgl_full; merge_outputs=preallocated | 20.621 | 16.237 | 1.270 |
| merge | astra_style | 0 | 5/5 | complete | pass | SGLang sgl_kernel; contract=sgl_full; merge_outputs=preallocated | 68.115 | 68.434 | 0.995 |
| merge | relay | 0 | 5/5 | complete | pass | SGLang sgl_kernel; contract=sgl_full; merge_outputs=preallocated | 68.631 | 64.820 | 1.059 |

History is newly constructed on three source-only shapes before target search. The earlier 12-record FP32 standalone bank, the offline 85-record extension, and released `*_ultimate.cu` artifacts are excluded from retrieval. Source construction is separate work and must not be described as free.

The initial qualified implementation can be retained if no generated candidate improves it. Correctness of the returned kernel therefore does not imply successful optimization. Search diagnostics and independent final measurements are separate records.

Source records and qualification records are excluded from this target table. Excluded run records by phase: {"source": 3}.

See [protocol.md](../../astra_trial/protocol.md) for the design and qualification requirements. Input hashes are in `report_manifest.json`.
