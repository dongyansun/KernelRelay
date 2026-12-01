# KernelRelay first controlled study protocol

Protocol date: 2026-11-05. Status: local Qwen pilot frozen; formal Codex study deferred pending user review.

This protocol must be frozen before target model runs. Record its SHA-256, the
source-bank hashes, source revisions, model identifier, quantization, decoding
settings, task manifest hash and budget configuration in each run directory.
Use separate development tasks for changes to prompts, budgets and retrieval.
Any later change creates a new protocol version and a separately labelled cohort.

## Research questions and comparisons

| Experiment | Question | Conditions | Starting point |
|---|---|---|---|
| E1 | Does reuse reduce the cost of obtaining a correct, fast target kernel? | M0: no historical code or experience; M1: historical implementation only; M2: implementation plus experience | Target specification; generation/retrieval, adaptation and repairs are included |
| E2 | Does Retrieval 2 select useful experience beyond supplying examples? | M1: no experience; M2-random: compatible random experience; M2: bottleneck-matched experience | Identical validated target seed and initial profiling for all conditions |
| E3 | Does specialized collaboration help with equal information and resources? | M1 versus S1; M2 versus S2 | Identical validated target seed; same historical access within each pair |

M denotes the complete specialized multi-agent workflow; S denotes one agent
performing those roles. M2 is KernelRelay. E3 tests the complete collaboration
design, including role-specific context; it does not isolate context routing.
All conditions retain their own current-task feedback and previous attempts.

## Scope and sample size

First study: four target workloads spanning two families (residual RMSNorm and
SiLU-and-multiply), with three independent stochastic runs per condition. Include
already-supported shape controls and changes requiring code adaptation. Fix exact
contracts and target IDs in `tasks/catalog.json` before evaluation. Source tasks,
development tasks and target tasks must have distinct IDs and declared relationships.

E1 requires 36 full-adaptation runs. The shared-seed stage has five conditions
(M1, M2-random, M2, S1, S2), requiring 60 runs. Its M1/M2 observations are reused
in both E2 and E3, giving 96 unique target runs, not 120 independent observations.
Represent shared observations with `experiment: ["E2", "E3"]`; preserve one
`run_id` and one raw trajectory. Bank building and engineering smoke tests are
additional and excluded from the target sample size. A later twelve-target study
is an expansion; development pilot results cannot be relabelled held-out results.

Each repetition uses a fresh agent context and private run-local state. Record
sampling seeds where supported; do not claim a provider seed guarantee if none
exists. Randomize/interleave condition execution order within each task and repeat.

## Model and GPU execution

The user selected local Qwen for development/pilot work only. The formal three
experiments use the existing Codex connection with configured model
`gpt-6-astra` and reasoning effort `high`. Record the exact runtime-resolved model
identifier and configuration. Qwen development results must be phase=development
or pilot, never pooled into the formal Codex result tables. Build the formal source
experience bank with the same Codex configuration; any use of a Qwen-built bank
must instead be declared as external fixed history and analysed separately.

The model, revision, quantization, context limit and decoding parameters must be
identical across compared formal conditions. Calibrate total budget and serving
cost before the batch. A Codex connection smoke test consumed 20,600 input tokens
(including 13,184 cached) and 9 output tokens; it did not optimize a kernel and
is excluded from all experiment results. Account for this systematic CLI context
overhead in every call rather than counting only the user prompt.

Record GPU model, driver, CUDA compiler, architecture and evaluator revision.
Serialize kernel timing and profiling. If model inference shares the GPU, stop
inference activity during these measurements and use the same server residency
configuration for all methods and runtime references. Report model serving time
in elapsed optimization cost. Do not infer serving-level speedups from standalone
kernel latency.

## Search and resource budgets

Provisional maximum: twelve generated candidates per complete E1 run, including
initial adaptations and all repair attempts. Candidate count and compile attempts
are separate counters. Choose common token and elapsed-time caps on development
tasks and freeze them in the run configuration before target evaluation. No method
receives extra calls because it has more roles. If an API lacks an exact hard token
cap, bound output requests by remaining allowance, stop scheduling calls when the
remaining budget is insufficient, and report actual consumption and any overshoot.

E2/E3 use a common post-seed optimization budget. Report the common seed acquisition
cost separately; do not compare twelve post-seed edits with twelve full E1 edits
as if they were the same complete-task budget. Profile, retrieve, adapt and repair
costs are included in the applicable stage ledger. Final independent held-out
validation/timing cost is reported separately from the search budget.

Stop when a resource cap is exhausted or no candidate remains. Reaching the target
is logged but does not stop a fixed-budget run. Return the fastest validated
candidate; an invalid candidate is never promoted for having a shorter runtime.

## Historical data and retrieval controls

Freeze implementation and experience banks before target evaluation. Every record
has source-task provenance and measured before/after evidence. No exact target
implementation or target optimization trace may enter historical retrieval.
A trusted exact-target implementation may be used as a hidden runtime reference.
Each run can append to its private history, never to a bank available to later runs.

M2-random and M2 use the same compatibility filter, record count, record format and
context cap. Log actual context tokens, eligible IDs, selected IDs, ranking scores,
action adopted by the Planner, and resulting code changes. The no-experience arm
keeps the same current profiling evidence. If fewer than the requested records are
eligible, both selectors receive the same reduced count. If there are no eligible
records, both use the declared no-history fallback. If the eligible pool produces
identical selections, mark the task as uninformative about ranking rather than
claiming a retrieval-quality comparison.

Generic expert advice, predicted gains and measured historical experience are
separate record types. Missing profiler evidence is unknown, not zero or a fabricated
bottleneck. Failure to implement an action correctly does not establish that the
action itself is ineffective.

## Validation and measurement

The trusted evaluator is independent of the agents. Search tests and held-out
validation inputs are separate. Validate all outputs and documented in-place writes,
including layout/stride handling, against the task reference and predeclared
numerical tolerances. The Tester may add tests but cannot weaken acceptance tests.

Time only correct candidates using the same warmup/repetition and CUDA graph/event
protocol, without NCU instrumentation. Record sample distributions and remeasure
parent and promising child under paired conditions. Set the minimum detectable
improvement from development measurement variability before target evaluation.
Profiler outputs diagnose performance; the independent uninstrumented measurement
provides the latency used for final results.

Runtime references must satisfy the exact target contract. Record per-task reference
latency before method evaluation. Use compatible source/expert kernels and a
low-cost deterministic adaptation/parameter-tuning control where applicable.
Freeze the target speedup threshold per task using external references, not the
best result of M2. Do not exclude tasks because KernelRelay did not improve them.

## Metrics

E1: correctness rate over all scheduled completed/failed runs; best valid latency;
speedup relative to the fixed target-compatible reference; target attainment rate;
tokens, elapsed time, candidate and compile attempts; and best-valid speedup versus
cumulative tokens/time. Report initial bank construction separately and, if useful,
its amortization over a declared number of target tasks.

E2: final latency/speedup; correct-and-faster edit rate (edits correct and faster than
their parent beyond the noise threshold, divided by all attempted edits); repeated
ineffective changes; and attempts/tokens/time to target. Repeated action labels alone
are not repeated ineffective changes: inspect the parent context and actual patch.

E3: correctness, fixed-budget speedup and target attainment, plus tokens/time/candidate
attempts to the same target. Hold model, information access and total budgets equal.

Target non-attainment remains in the denominator. Cost-to-target statistics are
conditional on attainment and must appear beside the attainment rate; missing or
unreached values are `null`/NA, never zero. Conditional performance aggregates include
only independently valid kernels and are labelled as such. Report individual task
results alongside aggregate statistics. Three repeats characterize variability;
they do not alone establish broad generality or robust statistical significance.

## Result record contract

One JSON object per run, or JSONL of run objects. Required identity fields:
`run_id`, `experiment` (E1/E2/E3 or a list), `variant`, `task_id`, `repeat`, `phase`.
Formal report phases are `confirmatory` or `evaluation`; `smoke`, `baseline`,
`development`, `calibration` and bank-building records are excluded by default.

Record `status`, `correct`, `baseline_latency_us`, `best_latency_us`, `speedup`,
`tokens`, `elapsed_s`, `candidate_attempts`, `compile_attempts`, `target_speedup`,
`target_reached`, `tokens_to_target`, `time_to_target_s`, `attempts_to_target`,
`valid_faster_edits`, `repeated_ineffective_edits`, `bank_build_tokens`,
`bank_build_s`. Also record `model`, `model_revision`, `quantization`, `protocol_hash`,
`bank_hash`, `seed_hash`, `budget_config`, `evaluator_hash` and links to raw artifacts.

Incomplete or failed runs remain visible. Infrastructure interruptions should be
labelled separately; a retry gets a new run ID and an explicit replacement link,
not silent deletion. Do not pool incompatible models, protocols or budget cohorts.

## Research skill and upstream provenance

The requested [Auto-Research-Skills hub](https://github.com/brycewang-stanford/Auto-Research-Skills)
includes Orchestra Research's autoresearch skill. Its experiment-first workflow
is applied here through frozen protocols, inner run/measure/record loops, periodic
cross-run analysis, explicit negative results, and a persistent research log.
This task uses the existing proposal rather than initiating another literature survey.

- [Autoresearch skill upstream](https://github.com/Orchestra-Research/AI-Research-SKILLs/tree/main/0-autoresearch-skill)
- Astra source commit: `34380e20a6714794202c0079d397b00c1b71b6f2`.
- KernelBlaster source commit: `84237f91a391971e566cd9066bfb7e9514e957ee`.
- [Astra](https://github.com/Anjiang-Wei/Astra): specialized roles, prompts and kernel fixture basis.
- [KernelBlaster](https://github.com/NVlabs/KernelBlaster): memory structures, state/action representation and profiling integration basis.

Adapted code must retain provenance and applicable license notices. KernelRelay is
an adapted integrated system, not an exact reproduction of either upstream paper.

## Engineering calibration notes (before formal freeze)

- Local Qwen smoke exposed drift when comparing a final kernel to a baseline timed much earlier. Formal final speedups therefore use three independent paired reference/candidate measurements in randomized order, with held-out inputs. The candidate is selected using search data before these measurements; final timing does not guide further optimization. Keep search-time baseline and threshold-crossing events separately.
- Historical action filtering currently checks basic hardware, dtype and family compatibility. Planner assumptions are stored but marked unverified unless independently checked. The random control is therefore **basic-compatible random retrieval**, not a guarantee that every proposed optimization transfers correctly.
- A real Codex CUDA-generation probe used 23,981 input tokens (13,184 cached), 1,363 output tokens and 31.14 seconds. Total 25,344 tokens includes CLI context. This is engineering cost calibration, not a formal optimization result. The user deferred all formal batches until after reviewing local pilot tables.

## Local pilot freeze: 2026-11-05

This preliminary cohort uses local Qwen3-Coder-30B-A3B-Instruct Q4_K_M on one
RTX A6000, with the pinned model and llama.cpp provenance in
`inference/provenance.json`. It is a development pilot, not paper-table evidence.
There is one stochastic run per task/condition: twelve E1 runs and twenty shared-seed
runs for E2/E3, yielding 32 unique target observations. The four target IDs above
are fixed; source-bank generation used the four separate source task IDs.

Every target run has at most three generated candidates, a 60,000-token dispatch
threshold, and a 600-second search-time dispatch threshold. Output is capped at
4,096 tokens per call, temperature is 0.6, retrieval returns at most two records
under a common 12,000-character experience-context cap, and role calls use the
same model. Tokens include input and output across all specialized calls. Limits
checked between operations can overshoot; actual usage and overshoot are retained.
The fixed performance target is 1.10 times the deterministic target-compatible
reference speed. A correct edit counts as faster when its latency falls by more
than 2 percent; this is a pilot screening threshold, not a statistical significance
test. Search candidates are independently validated and final speedups use three
paired reference/candidate timing rounds on held-out values.

The frozen experience bank contains twelve measured transitions from
`results/qwen-source-bank-dev01/experience_bank.json`. Source-bank engineering
changed during construction, so its tokens and elapsed costs are reported as
development setup expenditure, with source revisions disclosed. No source
performance comparison is treated as a controlled experiment. All target runs
use the same final controller, evaluator, protocol and bank hashes.

Compilation uses an isolated content-addressed cache for each run. Reference
setup uniformly prewarms the reference binary within that run; generated-code
builds are reusable only within that same run. Compile attempts count logical
candidate/source compilation requests, while actual nvcc invocations, cache hits,
measurement calls and compilation time are logged separately. Paired timing still
executes correctness and timing independently on every invocation. Reference setup
and final validation costs are identified separately; elapsed target optimization
cost includes inference, retrieval, repair and profiling. The model remains GPU
resident, but inference and kernel measurement execute sequentially.

The pilot has one retrieved upstream implementation per compatible family and a
best-observed-candidate continuation policy, not a general branching tree search.
Implementation selection and bottleneck/action ranking are deterministic prototype
heuristics. Conclusions are limited to these four FP32 standalone contracts;
they are not end-to-end serving results or comparisons against production SGLang.
Report per-task outcomes, negative edits, budget use and ranking overlap. One
repeat cannot establish robust statistical superiority of any method.
