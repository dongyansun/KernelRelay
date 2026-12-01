# Astra-aligned pilot

This is a separate local-Qwen/A6000 prototype. It preserves Astra's three kernel
families, released initial CUDA implementations and five optimization rounds,
with explicit transport, testing, contract and timing adaptations. It is not an
exact reproduction of the upstream o4-mini/H100 experiment. See [protocol.md](protocol.md).

The fixed plan has three source-only runs followed by six target runs:

| Family | Source shape | Target shape | Dtype |
|---|---|---|---|
| RMS | 128×4096 | 1024×8192 | FP32 |
| SiLU × multiply | 16×4096 | 32×8192 | FP16 |
| Merge | 512×40×128 | 768×32×256 | FP16 values; FP32 log2 scores |

Both compared target methods use the same specialized roles. `astra_style`
starts from the qualified v1 with no historical optimization evidence.
`relay` receives source-only best code as context for a first-round adaptation,
plus measured source history. It starts from the same qualified v1 as the control;
adapting retrieved code consumes round 1 and is not a free candidate. Thus this
tests the combined reuse design, not an isolated experience or agent-count effect.
Use the same full RMS input+residual repair in both initial code paths; preallocate
merge outputs for both runtime reference and candidate. Freeze qualification,
source bank and evaluator before target runs. Do not retrieve released ultimate
implementations, earlier FP32 bank records or public expert priors in this cohort.

## Reporter contract

`report.py` reads per-run `result.json` files recursively. Evaluator reports without
`run_id`, partial snapshots, and non-target phases do not become target results.
Each completed target run contains:

```json
{
  "run_id": "unique recorded ID",
  "phase": "astra_development",
  "variant": "astra_style or relay",
  "kernel": "rms or silu or merge",
  "task_id": "immutable target workload ID",
  "repeat": 0,
  "status": "complete or explicit failure status",
  "correct": false,
  "reference_label": "exact qualified package/version/API",
  "baseline_latency_us": null,
  "optimized_latency_us": null,
  "speedup": null,
  "rounds_requested": 5,
  "rounds_completed": 0,
  "source_task_ids": []
}
```

This is a schema illustration, not an experimental observation. `repeat=0`
identifies the one pilot run; decoding/order seeds are separate fields. `family` is
accepted as an alias for `kernel`; `best_latency_us` for `optimized_latency_us`.
Correct results need a measured positive selected-kernel latency. A missing
reference keeps speedup unavailable. Failed results do not receive a speedup.
Use `phase="source"` for source construction and `phase="qualification"` for
setup checks. An interrupted search remains a failed target run with its actual
round count and consumed costs; do not erase it by rerunning under the same ID.

Supply `model`, `provider`, `model_revision`, `quantization`, `protocol_hash`,
`controller_hash`, `evaluator_hash`, `task_manifest_hash`, `decoding`, `contract`,
`measurement_scope`, `final_measurement_protocol`, `roles_adapter_sha256`,
`contracts_hash` and `model_client_hash`. These are compared across the cohort.
Also supply `initial_code_sha256` and `task_contract_sha256`; these must agree
between methods within each kernel family, but naturally differ across families.
Include this metadata in aborted runs as well as successful runs. Explicitly
mismatched cohorts are rejected; missing metadata is disclosed. Store `bank_hash`, selected
implementation hash, all source IDs, environment versions and final paired
report paths. The main table reports correctness, reference/selected latency in
microseconds and speedup. Tokens, model calls, elapsed time and other costs remain
in the raw result, without becoming the primary comparison.

Store actual target workload IDs in `cases` and historical workload IDs in
`source_case_ids` (strings) or `source_cases` (objects with `case_id`). The reporter
rejects overlap between these actual IDs; the `source:` and `target:` prefixes in
run/task names alone cannot establish a disjoint source split. The runner also
enforces its fixed source-case allowlist before providing history to agents.

Final baseline and selected-kernel latencies are the respective medians of three
paired measurement repetitions' means. Each repetition contains 20 warmups and
100 recorded CUDA-event samples. Retain every sample and actual order seed; a
repeated seed is not three randomized orders. Speedup is the ratio of those two
medians, not an average of per-repetition speedups.

Run from the workspace root, placing output outside the input tree:

```sh
python3 astra_trial/report.py RESULTS_DIRECTORY \
  --output astra_trial/reports/local-qwen
```

An existing empty input directory produces six explicitly unrun rows and no
fabricated metrics. Output files are `results.md`, `results.csv`, `runs.json`,
and `report_manifest.json`. One target run per condition gives no confidence
interval for model/search variability. Absolute latency and speedup apply only
to the qualified reference, workload, numerical contract and measurement scope.

Retrieval uses declared contract/code features and actual source outcomes. No NCU
counters are collected; the current hardware bottleneck remains unknown. This
pilot therefore does not test the full proposed bottleneck-guided Retrieval 2.
The held-out SiLU suite includes fixed independent row gates, in addition to the
upstream broadcast-gate distribution.

## Completed development result

The clean nine-run cohort completed: three source trajectories and six target
comparisons. See [the Chinese result summary](../reports/astra-qwen-dev02/SUMMARY.md).
All six returned implementations passed independent validation. Each condition
has one optimization run; five candidate rounds include repairs. Earlier dev01
source-only attempts are retained separately because compiler diagnostics were
not initially passed to the agents. The task Qwen server and SSH tunnel have been
stopped; model weights and the isolated environment are retained for reuse.

## Execution status and entry points

The VPN connection has been restored. USC DNS resolves `gpu-host` to
`GPU_HOST_ADDRESS`; `--ssh-address GPU_HOST_ADDRESS` preserves the original hostname
SSH key while avoiding a stale local DNS cache. Environment setup and execution
progress are recorded in `execution_status.json`. Earlier pilot measurements
remain in their original results directory and must not be copied into this table.

1. Restore SSH access and run `environment_probe.py` with the intended remote
   Python. It records the actual `torch.utils.cpp_extension.CUDA_HOME` compiler,
   Torch/CUDA compatibility, SGL imports, GPU and model-file availability. Choose
   a compatible isolated environment before installing or running anything;
   the old Torch cu118 environment has not been qualified for this experiment.
2. Synchronize the new `astra_trial/evaluation` files plus the pinned Astra
   source/test files to `/path/to/kernelrelay`. Qualify the common
   seed for each family on both its source and target cases. Use strict
   `sgl_full`, preallocated merge outputs, and `phase=qualification`; preserve
   the resulting local files as `QUALIFICATION_DIRECTORY/{rms,silu,merge}/result.json`.
   See [evaluation/README.md](evaluation/README.md) for evaluator commands.
3. Start the pinned local Qwen server and its SSH tunnel using the existing
   [inference setup](../inference/README.md). GPU evaluations and generation are
   serial; do not start a second experiment on the same GPU.
4. Preview the nine commands with `batch.py`. Once environment and all seed
   qualifications pass, add `--execute --qualification-dir ...`.

```sh
python3 astra_trial/batch.py \
  --output results/astra-qwen-dev01 \
  --remote-python /PATH/TO/QUALIFIED/ENV/bin/python
```

The batch executes all three source trajectories before the six target runs,
freezes bank/code hashes, checks qualification against the actual initial source,
and preserves failed attempts. A new nonempty output directory is never reused.
It calls only the local HTTP model provider; this entry point does not launch
the deferred Codex experiment. Generate the table with `report.py` after execution.
