# Astra-aligned KernelRelay pilot

**Status: experimental design fixed; execution pending environment qualification.**
The current scope is a local-Qwen development pilot: three kernel families, five optimization
rounds, and two methods, initially six target runs. Formal Codex experiments and
claims of reproducing Astra's published speedups are outside this cohort.

## Question and comparison

Does a source-workload implementation and its measured optimization history help
an Astra-style optimizer produce a faster correct kernel on a new workload within
five generated-candidate rounds?

| Method | Initial implementation | Historical optimization evidence | Target loop |
|---|---|---|---|
| `astra_style` | Contract-qualified upstream `*_v1.cu`, with any required deterministic interface repair | None | Astra-style specialized agents, five rounds |
| `relay` | Same qualified v1 seed; source-only best code supplied as context for the first generated adaptation | Compatible source-only records | Same agents, tools, validator and five rounds |

The retrieved code is context, not a free replacement candidate. Adapting it
consumes round 1; both arms begin from the same qualified v1 and receive five
generated candidates. This comparison jointly changes implementation reuse and history access. It does
not isolate experience retrieval from code reuse, or prove that multiple agents
outperform a single agent. Both arms use the same model and specialization.

The upstream release has an OptimizationStrategist, CodeGenerator,
CorrectnessTester, Benchmarker, and an Orchestrator whose calls primarily receive
notifications. Its script defaults to five generated versions after `v1` and
uses `o4-mini` for all five agents. The local-Qwen/A6000 execution is an **adapted
Astra-style pilot**, not an exact reproduction of the o4-mini/H100 experiment.
Record the exact local model revision, quantization, decoding, hardware, package
versions and changed orchestration details before running.

## Fixed minimal source/target split

All proposed shapes occur in the released test scripts. Source and target shape
IDs must remain disjoint; they are not selected after inspecting target outcomes.

| Family | Source workload, history only | Target workload, two compared runs | Dtype / semantics |
|---|---|---|---|
| Residual RMSNorm | `(128, 4096)` | `(1024, 8192)` | FP32, `eps=1e-5`; in-place input and residual outputs |
| SiLU × multiply | `(16, 4096)` logical output | `(32, 8192)` logical output | FP16; contiguous concatenated input `[B,2D]`, output `[B,D]` |
| Merge state | `(512, 40, 128)` | `(768, 32, 256)` | FP16 values, FP32 log2 scores and output scores |

Start with FP16 SiLU/merge because the released scripts save their summary CSVs
for FP16. BF16 is a separately labelled extension after qualification; do not
average FP16 and BF16 or relabel either as FP32. A shape already accepted by the
source implementation still tests cross-shape performance reuse, not necessarily
functional adaptation. State this distinction when interpreting the result.

The fresh history comprises one source-only optimization trajectory per family,
with five generated source candidates. Freeze all source code,
failures, timing records and record IDs before either target arm starts. This adds
three source runs; the six target runs are the comparison itself. Source
construction costs are retained separately in raw records.

Do not use the released `*_ultimate.cu` as a retrieved start or agent context: its
optimization provenance does not establish that these target cases were held out.
Auditing that code for API semantics is distinct from supplying its optimization
transformations to the agent. If an ultimate artifact is benchmarked later, label
it as an external expert artifact and keep it outside retrieval and target search.

Do not import the previous 12-record bank as measured evidence for this cohort.
It used different standalone contracts, FP32 tensors and, for RMS, an explicit
out-of-place two-output API. Those measurements are not FP16/BF16 measurements
and do not certify compatibility even for the new FP32 in-place RMS task. The
85-record offline extension also remains outside this comparison unless a later
protocol explicitly adds a separate arm. Unmeasured expert advice cannot acquire
measured status by being retrieved.

## Qualification before model calls

Freeze an environment manifest and deterministic evaluator before target search.
Qualification is a separate phase, not an agent result or a free optimization
round. It checks imports, CUDA compilation, declared dtype and shape coverage,
stream behavior, numerical outputs, mutation, and the timing path.

1. **RMS mutation:** the released v1/ultimate write `input` but do not update
   `residual`; the released Python correctness check compares only `input`.
   Inspect the pinned `sgl_kernel.fused_add_rmsnorm` contract. This comparison
   honors its full in-place input and residual outputs and applies
   the same minimal semantic repair to both initial kernels before freezing.
   Preserve the original files and record the exact patch. Input-only upstream
   qualification can be retained for diagnosis, but is not the target contract.
2. **Merge logarithms:** released CUDA uses `exp2` and `log2`. The independent
   oracle must merge log2 scores, validate both output values and FP32 scores,
   and use a numerically stable formulation. Natural-log `exp/log` is a different
   operation. Define treatment of non-finite scores before admitting them into
   the task contract; start from declared finite inputs, including equal and
   strongly imbalanced scores.
3. **SiLU layout and values:** keep concatenated layout and the actual declared
   dtype. The released test broadcasts one gate vector across the batch; add
   fixed independent row gates to the held-out correctness suite so a batch-specific shortcut
   is not silently accepted. Inputs must remain unchanged.
4. **Reference:** qualify a pinned `sgl_kernel` API where available. Record its
   package/version, API/export, mutation/output convention and numerical results.
   If it cannot be qualified, report the production reference as unavailable.
   Do not silently substitute the Astra starting implementation under an SGLang
   label. The initial v1 latency may be shown as a separate starting-point metric.
5. **Numerics:** retain the released starting tolerances where appropriate:
   RMS FP32 `rtol=1e-5, atol=1e-6`; FP16 values `rtol=1e-2, atol=5e-3`;
   merge FP32 scores `rtol=1e-6, atol=1e-6`. If qualification demonstrates a
   necessary tolerance change, document its numerical basis and freeze it before
   model-generated candidates. No post-result loosening is allowed.
6. **Fair calls:** benchmark identical output-allocation conventions. The released
   merge benchmark passes `None,None` to SGL while preallocating candidate outputs;
   copy neither asymmetry nor the reported speedup without checking the API.
   Keep input restoration and output initialization outside timed regions.

The released RMS test checks correctness only on its first shape; this pilot
checks every target case and both required in-place outputs. The release also
benchmarks versions regardless of correctness. Incorrect candidates may be
diagnosed but never contribute latency or speedup to the valid result table.
Its `_find_best_version` docstring mentions a fallback heuristic that is absent
from the inspected function body; do not use a missing/invalid return as success.

The trusted tests are fixed and shared between arms. Unlike upstream's default,
the Tester does not generate the accepted suite. It interprets actual host-owned
test results without changing pass criteria. Actual upstream Strategist/Coder
prompt builders and role instructions are adapted to JSON HTTP generation; host
orchestration replaces notification-only Orchestrator calls. Tester and Benchmarker
reviews do not certify correctness or invent profile counters. This is a stated
method adaptation, not an unmodified execution of the upstream Agents SDK.

## Five-round search and final measurement

One round permits one generated code candidate followed by deterministic
compilation, correctness checks and, only if correct, timing/profiling. Parse,
compile and correctness failures consume a round. Repairs consume a subsequent
round; retries must not create hidden extra candidate opportunities. Both arms
receive five rounds, the same per-call limits, same tools and the same decoding
configuration. Record role calls and tokens, but tokens are secondary accounting,
not this pilot's principal outcome or an assertion of equal consumed resources.

Any safety timeout is fixed before the first target run. If it stops a run early,
retain its status and completed round count; do not silently replace its result
with a more favorable retry. Infrastructure failures before any model/search
activity may use a separately logged setup retry. Preserve original attempts.

Supply the source-only best implementation as context for the first generated
adaptation, counting that adaptation among the five candidates. Rank compatible
source experience using contract/code features and actual source outcomes.
This setup collects no NCU counters: the current hardware bottleneck is unknown.
Consequently it does not test the full proposed current-bottleneck-based
Retrieval 2 mechanism. All target feedback stays task-local. Neither
arm can read another target run's code, timing, or history. Immutable bank hashes
and explicit allowlists should enforce the boundary.

Select the best search-valid candidate without using held-out inputs. Independently
validate it on held-out values before reporting. A failed candidate can fall back
through the predeclared search-ranked valid archive, including the qualified
initial implementation. Record the selected candidate and whether any generated
candidate improves on the initial implementation; retaining a valid seed is not
evidence of an optimization gain.

Primary timing follows the released application-call scope: CUDA-event timings,
20 warmups and 100 recorded calls per independently repeated measurement. Include
the same work on both sides of the wrapper boundary and exclude test-data setup.
For final reporting, interleave/randomize reference and selected-candidate order
over three measurement repetitions and keep the full samples and order seeds. Do not compare a
fresh candidate timing with a stale reference timing. Final baseline and candidate
latencies are their respective medians of the three per-repetition means; the
reported speedup is the ratio of those two medians. CUDA graph
kernel-only timings may be a separate diagnostic, never mixed with these latencies.

RMS input/residual tensors must be restored before each measured call; repeatedly
normalizing already modified buffers changes the workload. Use the declared
current stream and synchronize appropriately. GPU timing is serialized and local
model inference must not share the timed GPU concurrently. Compilation flags and
fast-math policy are the same for corresponding source/candidate builds and are
recorded. Differences from a prebuilt SGL reference remain visible.

## Results and provenance

Main table: kernel, method, requested/completed rounds, independent correctness,
**reference latency (µs), selected-kernel latency (µs), speedup**. State the reference
name beside each row. Failure or unavailable baseline means `NA`, never zero or an
invented speedup. Add starting-v1 latency separately if measured. Show all six
target conditions; one run per condition supplies no run-to-run confidence interval.

Raw JSON retains tokens, calls, elapsed time, compilation data, source construction
costs and profiles without ranking methods by tokens in the main table. Record
model/package/hardware versions, source and target IDs, role prompts, all code,
qualification decisions, search/final timing samples, bank/source hashes and exact
protocol revision. Keep this cohort separate from the earlier 32-run standalone
Qwen pilot and any future formal Codex study.

Reporter input schema is documented in `README.md`. Pending qualification items:
actual SGL package/API, correctness of the common RMS repair, exact model/environment,
and implementation of the declared timing protocol. Source and target shapes,
dtypes, five-round budget and nine-run total are fixed above. Qualification may
identify an unsupported case, but may not silently replace it or
select a target because its observed optimization result is favorable.

## Inspected upstream sources

Pinned Astra commit: `34380e20a6714794202c0079d397b00c1b71b6f2`.

- [Optimizer and five o4-mini roles](https://github.com/Anjiang-Wei/Astra/blob/34380e20a6714794202c0079d397b00c1b71b6f2/cuda_kernel_optimizer_multi.py).
- Local released scripts: `../vendor/Astra/test/rms/rmsnorm_test.py`,
  `../vendor/Astra/test/silu/test_silu.py`, `../vendor/Astra/test/merge/merge_test.py`.
- Local initial kernels: matching `rms_v1.cu`, `silu_mul_v1.cu`, `merge_v1.cu`.
- [Upstream README](../vendor/Astra/README.md) records five default iterations,
  command-line API choices, and the publication link. Its arXiv badge text and
  linked identifier differ; use a verified paper identifier in the manuscript.
