# Next-version offline retrieval replay

No model or GPU calls were made. These selections do not establish correctness, speedup or optimization benefit.
The running 32-run pilot uses its original frozen bank. This is a separate candidate bank and policy replay.

- Bank: 12 unchanged measured records + 73 unmeasured expert priors = 85 records.
- Replayed 36 actual query events across 16 runs and 4 tasks.
- Selected expert-prior slots: 0; measured-observation slots: 72.
- Same ordered top-2 as v1: 36/36 events.
- Observed matched-selection reconstruction mismatches: 0.
- Skipped events without a safely reconstructable query: 12.

Queries come from recorded transition diagnoses (with parent candidate and code hash), or the actual initial parent profile for step 1. Later missing parent states are never inferred. Several events may share a query; this count is not a count of independent workloads.

| Task | Query events | Events selecting a prior | Same ordered top-2 | Best prior rank range |
|---|---:|---:|---:|---|
| rms_shape | 9 | 0 | 9 | 3–7 |
| rms_strided | 9 | 0 | 9 | 3–7 |
| silu_interleaved | 9 | 0 | 9 | 6–7 |
| silu_shape | 9 | 0 | 9 | 6–6 |

The score structurally favors measured records that share family and task features: e.g. memory-bound RMS history receives bottleneck 4 + family 1 + features 2 = 7 even for an invalid historical patch, while a generic matching expert prior receives 4. Unknown-query records receive no bottleneck match, but specific history still receives family/feature bonuses. The JSON reports maximum prior and measured scores per query. No prior-specific boost is applied. An unchanged top-2 is policy behavior, not evidence that the old records are more applicable, more accurate, or better advice, nor that expert rules are ineffective.

The JSON records every selected ID, score component, top prior rank, input file hash and observed selection. Agent-reported used IDs are retained as self-reports only.
