# Independent CUDA evaluator

`evaluate.py` uses only Python's standard library. Run on the GPU host with CUDA 12.9:

```
python3 evaluation/evaluate.py --task rms_strided --candidate tasks/baselines/rms.cu --output results/example --phase heldout --profile
```

Python API:

```
from evaluation.evaluate import evaluate, evaluate_pair
result = evaluate(task_id, candidate_path, output_dir, phase='search', profile=True)
paired = evaluate_pair(task_id, parent_path, child_path, output_dir, repeats=3)
```

`result.json` contains correctness status, uninstrumented median latency and seven raw CUDA-graph samples, compilation/evaluation/profiling time, compiler resources, source and driver hashes, and real NCU measurements when requested. `compile.log`, `run.log`, and optional `profile.csv`/`profile.log` are retained. `status` is valid/incorrect/compile_failed/runtime_failed/timeout/tool_missing. An invalid candidate never receives a performance value. NCU failure does not invalidate a separately correct/timed candidate; it is reported as unavailable diagnostics. Treat missing metric values as unknown.

Timing and profiler processes serialize with `/tmp/kernelrelay-gpu-evaluation.lock`. This protects concurrent evaluator processes, not an unrelated LLM server: the orchestrator must also avoid GPU model inference during timing. CUDA graph timing is warm-cache and kernel-only; optimization cost is separately measured by the controller. Baseline output is not an end-to-end serving throughput result.

The trusted driver checks input immutability, both RMS outputs, and all output padding against a CPU FP64 oracle over five distributions. Search/heldout phases have different input seeds. The driver is compiled independently from the candidate and should not be included in agent editing contexts. Root orchestration must not feed heldout result diagnostics back into optimization.

`evaluate_pair` runs three independently launched parent/child pairs in reproducibly randomized order, retaining all raw outputs. Use it for promising changes/final comparisons; do not claim small effects below run-to-run variability.

Baseline checks on 2026-11-05 (RTX A6000, nvcc 12.9.86) are in `baseline_checks/`. All four deterministic baseline adapters pass five heldout value distributions. Incompatible unit-column RMS and concatenated SiLU source implementations fail on the stride/interleave targets, demonstrating real adaptation requirements. These are engineering validation results, not agent-experiment outcomes.

## Compiled-artifact cache

Successful builds are cached under `evaluation/build_cache/<namespace>/<key>/`. The key includes candidate bytes, trusted driver bytes, resolved nvcc path/version, and compiler flags (including target architecture). Every cache hit verifies recorded metadata and the executable SHA-256. A per-key process lock and atomic directory publication prevent partial builds or competing writers from becoming cache hits. Source-relative includes and volatile file/date/time macros disable caching.

Caching skips compilation only: every evaluate call still launches a fresh executable process, validates its inputs/outputs, and independently times correct code. Held-out checks are never satisfied by a cached correctness result. `compile_invocations` counts actual compiler executions; `cache_hit` records reuse; `compile_seconds` is zero on a hit. Compile commands/logs and the cache key remain available. Paired measurements sum actual compiler invocations over their independent evaluations.

Set `KERNELRELAY_COMPILE_CACHE_NAMESPACE` to the unique run ID for every single and paired evaluation. The value is SHA-256-hashed to a safe directory name; absent values use `default`. This isolates candidate caches across conditions/repetitions while allowing reuse within a run, including paired remeasurement. Keep logical compilation attempts distinct from actual compiler invocations; record cache policy/hits. Baseline/shared-seed prewarming must be the same in every applicable condition.
