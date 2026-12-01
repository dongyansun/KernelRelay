# KernelRelay debate development experiment

The six-run pilot is complete. See [measured results](../results/debate-qwen-dev01/SUMMARY.md).

The optional `--debate` flag extends the existing source-reuse controller:

```
Frozen implementation / experience retrieval
  -> strategist proposes one edit
  -> critic challenges correctness and performance assumptions
  -> strategist responds and selects one revised or defended edit
  -> coder produces one complete candidate
  -> trusted compiler, correctness checks and CUDA-event timing
  -> tester and benchmarker interpret actual reports
  -> next candidate (repairs consume the same candidate budget)
```

The critic cannot modify the evaluator or certify correctness. Its response and
the strategist's resolution are saved separately. A critic's agreement does not
skip validation. The final output remains the best independently validated
candidate, including the qualified starting implementation as fallback.

## Pilot protocol

- Local Qwen3-Coder-30B-A3B-Instruct Q4_K_M on the existing RTX A6000.
- Three previously evaluated target cases: RMS FP32 1024×8192, SiLU FP16
  32×8192, merge FP16 768×32×256 with FP32 scores.
- Relay control and Relay with one critic/rebuttal exchange per candidate.
- Same source-only banks, initial code, model, temperature, base decoding seed,
  trusted contracts and timing policy within each pair.
- At most three generated candidate rounds, 100,000 total tokens and 900 search
  seconds per run. Token/time limits are soft checks between operations; an
  in-flight call may exceed a threshold. Initial qualification counts toward
  search wall time. Independent final validation is outside the search budget.
- One run per condition; alternate arm order across families. The six-run
  manifest is frozen before execution. Historical banks are never updated.
- All model generation and GPU evaluations run serially. Qwen weights remain
  resident in both arms; no inference runs during benchmark execution.

Report final validity, newly generated candidate validity, selected latency in
microseconds, paired SGLang reference speedup, model calls, total tokens and
search wall time. A fallback pass is not a successful generated edit. Compare
kernel quality and overhead rather than claiming a quality-only win.

This pilot does not isolate the debate interaction from additional inference
compute. A later compute-matched self-refinement arm and repeated seeds would
be needed for that claim. It is not a formal Codex experiment or an Astra
reproduction. No inference about GPU bottlenecks is made without profiling.

## Commands

From the workspace root:

```sh
python3 astra_trial/test_debate.py
python3 astra_trial/debate_pilot.py \
  --output results/debate-qwen-dev01 --execute
python3 astra_trial/debate_pilot.py \
  --output results/debate-qwen-dev01 --report-only
```

Use a new empty output directory for each execution. The script uses only the
existing local HTTP model provider, not Codex. The original archived KernelRelay
snapshot is unchanged.
