# Reporting the local Qwen development study

The current target study is a **development pilot**, not the formal paper result.
It has four tasks, one run per condition, at most three generated candidates,
a soft 60,000-token dispatch threshold and a soft 600-second search-time threshold.
Final validation is outside the search-time threshold but inside reported elapsed
cost. Actual token/time overshoots remain visible.

There are 32 unique target runs: 12 complete-adaptation runs for E1 and 20
shared-seed runs. The latter supply E2 (12 observations) and E3 (16 observations)
with eight M1/M2 observations shared between them. Do not report those as 40
independent runs. Failed completed runs remain in correctness/attainment
denominators; missing runs are unrun, not synthetic failures. One repeat does not
estimate run-to-run variance.

Use the actual target result directory in place of TARGET_RESULTS:

```sh
python3 \
  report.py TARGET_RESULTS \
  --output reports/qwen-development-pilot \
  --phase development --expected-tasks 4 --expected-repeats 1 \
  --bank-runs results/qwen-source-bank-dev01 \
  --bank-file results/qwen-source-bank-dev01/experience_bank.json \
  --offline-extension-manifest extensions/kernelblaster_prior/artifacts/manifest.json
```

Place report output outside the input results tree. The reporter rejects duplicate
observations rather than silently choosing among copied/derived result files.
Partial snapshots are excluded automatically. Default phases remain confirmatory
and evaluation; explicit `--phase development` is required to include this pilot.

Outputs:

- `results.md`: three result tables, cost-to-target/edit diagnostics, bank cost and individual runs.
- `SUMMARY.md`: concise Chinese pilot summary with three tables, per-task E1 outcomes and metric definitions.
- `summary.csv`: aggregates, including separate logical compile requests, compiler invocations, cache hits and compile seconds when available.
- `runs.json`: normalized measured target records with original source paths.
- `bank_cost.json`: source-run costs counted once, with bank hash and source provenance.
- `report_manifest.json`: SHA-256 of every source result, bank and source manifest used.
- `setup_interruptions.json`: separately disclosed setup-only attempts, when present.

The three tables retain the same metric definitions, but E1 includes retrieval and
adaptation whereas E2/E3 start from a common validated seed. These cost scopes
must not be pooled. Geometric-mean speedup is conditional on valid kernels;
cost-to-target medians are conditional on reaching the target and are displayed
beside attainment counts. Missing/incomplete costs remain NA, never zero.

Bank costs are source-construction costs, separate from target inference costs.
The current development source bank spans recorded protocol revisions; report
those costs with provenance without claiming a uniform source performance study.
Its older compile counter is retained as recorded and is not directly comparable
to the new target logical compile-request metric.

The reporter refuses mixed explicit model, provider, model revision, quantization,
protocol, controller, task manifest, evaluator, budget or decoding cohorts. Different
repetition seeds are allowed; settings within one repetition must agree. E2/E3
require matching supplied seed hashes per task. Missing metadata is disclosed,
not silently certified. A supplied frozen bank must match M2/M2-random/S2 hashes.

Formal Codex experiments remain a later stage after user review. Never relabel
these Qwen development records as confirmatory data.

`interruption.json` and `execution_replacements.json` sidecars are discovered from
the target input directories. Setup exclusion requires an explicit pre-search
status with zero model calls and zero tokens; an interrupted search with model
usage must instead have a result record. Replacement IDs retain the same task
identity, so duplicate completed attempts are rejected. Missing setup duration is
unknown, not zero. These events do not silently disappear from the report.

The optional extension manifest records the isolated 85-record next bank as
unused in this cohort. The reporter rejects that claim if any target bank hash
matches the extension. This pilot used only the original 12 measured records;
the extension's 73 expert priors have no measured optimization outcomes here.

## Search curves

Generate the separate E1 token and time figures from actual traces:

```sh
/private/tmp/kernelrelay-plotting-venv/bin/python \
  figures/gen_fig_pilot_curves.py \
  results/qwen-pilot-20261105 \
  --output reports/qwen-development-pilot/figures
```

This temporary Python environment contains matplotlib. Any Python environment
with matplotlib can run the same script. Add `--include-running` only for an
explicit partial preview. The default uses completed runs, including failures.

The output contains two 4-panel figures (tokens/time), each as vector PDF and
300-dpi PNG, plus `pilot_e1_trace.csv`, provenance hashes and interpretation notes.
Curves show the current best search-valid archive at recorded candidate checkpoints
and the recorded search end. Paired remeasurements replace earlier archive timings;
there is no invented zero-time retrieval point or extension to the budget limit.
Final held-out measurements remain in the result tables and are not substituted
into the search trajectories. One repeat supports no confidence interval.
