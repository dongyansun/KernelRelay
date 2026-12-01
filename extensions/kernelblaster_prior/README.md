# KernelBlaster expert-prior extension (next version, offline only)

This directory adds the 73 released KernelBlaster strategy entries to an isolated
copy of KernelRelay's 12-record source bank. The resulting 85-record candidate
pool is **not connected to the running pilot**. It is ready for reviewing a new
cohort's retrieval and prompt behavior. It makes no accuracy or speedup claims.

## Provenance and evidence types

The released text comes from `NVlabs/KernelBlaster`, commit
`84237f91a391971e566cd9066bfb7e9514e957ee`,
`data/kernelblaster/optimization_database.json` (Apache-2.0).
`build.py` verifies the checkout commit and compares the working-tree JSON with
the pinned Git object. Every converted record retains its exact source group,
entry index, technique, JSON pointer, source hash, URL and license.

- `expert_prior`: all measured fields are explicitly `null`, including
  correctness and before/after timings. The exact source entry is retained under
  `upstream_entry_unmodified`. In particular, upstream `predicted_speedup=1.0`
  and `confidence_score=0.5` are initialization defaults, not measured outcomes.
- `measured`: the 12 original records are copied without changing their IDs,
  fields, provenance, invalid outcomes or missing parent timings. “Measured”
  includes failed patches and does not mean a successful speedup.

Source applicability is stored as a structured list of exact source conditions
with field names, text and JSON pointers. It is qualitative, unvalidated advice.
No operator-family, dtype, layout or GPU-architecture constraints are invented
for the public priors. `requirements={}` means no verified hard constraint was
published in this catalog; it does not establish compatibility with every task.
For example, “Use Tensor Cores for matrix operations” remains conditional advice,
not an assertion that RMSNorm is a matrix multiplication. Numerical-contract,
alignment, dtype and action-specific checks are still needed before execution.

The original expert catalog has no paired code differences or measured learning
history. This extension does not import mock outputs, the six footer snippets,
or the 184 starter implementations.

## Retrieval and state mapping

The extension reuses KernelRelay's frozen v1 compatibility function. Historical
records retain their family/dtype/hardware/source-task checks. Public priors are
generic candidates, not family-specific experiences. A candidate's eligibility
does not certify that its action is safe or useful for the target contract.

The unchanged scoring components are:

```
4 × coarse bottleneck match
+ number of overlapping task/diagnosis features
+ 1 × same operator family
+ 0.25 × clipped measured relative latency reduction
```

The final term is zero for priors. Unknown bottlenecks receive no match points.
Ties use stable experience IDs. No prior quota or extra prior bonus is used.
`none` and deterministic seeded `random` modes use the same eligible pool.

The following **KernelRelay mapping heuristic** broadens the source strategy
groups to the existing profile-query labels. It is not an upstream learned state
matcher and does not establish fine-grained target conditions such as bank
conflicts, cache misses, register pressure or launch overhead. Those source
conditions remain visible and unverified. Transfer guidance receives no
bottleneck bonus because the current query profiles device kernels, not PCIe.

| Source strategy group | Coarse retrieval labels |
|---|---|
| high_level_inefficiency | none |
| memory_bandwidth_saturated | memory_bound |
| memory_latency_bound | memory_bound |
| memory_bank_conflicts | memory_bound |
| cache_inefficient | memory_bound |
| compute_throughput_saturated | compute_bound |
| instruction_mix_suboptimal | compute_bound |
| thread_divergence_high | low_utilization |
| low_occupancy_register_pressure | low_utilization |
| low_occupancy_shared_memory | low_utilization |
| insufficient_parallelism | low_utilization |
| hybrid_bound | memory_bound, compute_bound |
| memory_compute_balanced | memory_bound, compute_bound |
| latency_memory_bound | memory_bound, low_utilization |
| api_overhead_dominant | low_utilization |
| transfer_bandwidth_limited | none |

This policy structurally favors histories with exact family/feature metadata.
For example, a matching RMS record receives `4 + 1 + 2 = 7` points even if its
patch was invalid, while a matching generic expert prior receives `4`. The
replay reports per-query maxima and all selected score components. Unchanged
top-2 selections therefore cannot validate that the old records are better or
more accurate. A separate test confirms priors can enter the top-2 when the
score warrants it; they are not silently excluded.

In the first saved snapshot, changing the pool alone leaves all 19 observed-query
top-2 selections unchanged. The historical records' additional family/feature
points explain this result under the current policy; this is not evidence that
our records are more accurate or produce faster kernels. Final counts should be
read from the refreshed replay artifact after the pilot completes.

## Build, test and replay

From the project root (`experiments/kernelrelay`):

```bash
python3 extensions/kernelblaster_prior/build.py
python3 -m unittest discover -s extensions/kernelblaster_prior -p 'test_*.py' -v
python3 extensions/kernelblaster_prior/replay.py
```

All generated files stay under `extensions/kernelblaster_prior/artifacts/`:

- `expert_priors.json`: 73 converted unmeasured entries.
- `next_bank.json`: 85-record pool, preserving the measured first 12 records.
- `manifest.json`: pinned source, hashes, counts and isolated-version status.
- `offline_replay.json` and `.md`: current recorded-query snapshot and selections.

Replay reads retrieval events for `M2`, `M2-random` and `S2`. It compares v1
matched top-2 and v2 matched top-2 on the **same actual query**, independently of
the run's observed retrieval mode. Queries come from a transition's recorded
diagnosis and parent hash, or only from the actual initial parent profile for
step 1. Later missing parent states are skipped, never reconstructed by guessing.
Observed selections and agent-reported used IDs are retained separately. A used
ID is a self-report, not a code-level or causal verification.

The replay records input hashes and per-query source hashes. Because the pilot
is live, this is a rolling snapshot; rerun after completion for final coverage.
No LLM, GPU, network or benchmark calls are made.

## Future integration boundary

`NextVersionBank.retrieve(...)` returns selected records, score components and
eligible/ranked IDs. `format_evidence(...)` is an integration-ready formatter
that explicitly labels each evidence type, preserves null measurements, and
raises if a context cap cannot hold all selected records. It is not wired into
the live role prompts. Any future integration should freeze a separate cohort
and retain the evidence notices and full cost accounting. Do not concatenate
rows from the original and extended-bank cohorts as equivalent conditions.

To isolate **measured-experience** reuse later, comparison arms should receive the
same expert-prior access. To study expert-prior retrieval itself, specify that
change as its own intervention. This directory does not decide or execute that
new experiment.

A later policy study could distinguish hard compatibility from ranking quality,
so absent family-specific metadata in generic expert advice is not confused with
evidence of lower action quality. No such ranking change is implemented here.
