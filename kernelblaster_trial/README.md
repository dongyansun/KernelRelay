# KernelBlaster local Qwen, matched Astra tasks

This pilot executes the released `RLNCUAgent` and its database/rollout/repair
methods. It does not run the earlier Astra-style controller. Vendor files are
unchanged; `run.py` adapts model transport and task execution by subclassing.

## Matched inputs

The three target cases, initial source hashes and trusted evaluator hash are
frozen in `task_manifest.json`. Qwen3-Coder-30B-A3B-Instruct Q4_K_M remains
resident on the same RTX A6000. Generation and GPU evaluation are serial.
The final evaluator uses the existing `sgl_full` contract, preallocated merge
outputs, heldout validation, and unprofiled CUDA-event measurements in us.

## Explicit adaptations

- Local HTTP generation at loopback port 18080 only; no cloud provider fallback.
- Upstream cloud-credential availability check overridden for the local model.
- Task contract appended to prompts: preserve the PyBind tensor exports rather
  than use the upstream standalone `launch_gpu_implementation` signature.
- Compilation and correctness use the existing trusted Torch-extension harness.
- NCU profiles one full candidate invocation after warmup, using profiler API
  capture and SpeedOfLight/LaunchStats/Occupancy sections. If the invocation
  launches multiple kernels, their elapsed cycles are summed. Missing NCU data
  fails the measurement; latency is never fabricated as cycles.
- No per-source-line NCU annotation is supplied; raw source and NCU reports are.
- One official rollout, at most five generated code attempts including repairs,
  at most sixty model requests. This is a bounded pilot, not the default full
  multi-rollout KernelBlaster configuration. A budget stop can interrupt replay
  finalization; raw official trajectory and candidate artifacts remain available.
- Final candidate selection uses the same unprofiled timing criterion as the
  earlier pilot, followed by independent validation. Search uses NCU cycles.
- Each task starts from a fresh copy of the released 73-entry knowledge base;
  no prior KernelRelay records or cross-target updates are injected.

Engineering dev01 failed at NCU process capture before model generation. Dev02
was stopped because the cloud-key availability check bypassed local-model
database analysis. Dev03 enabled local database calls, but an audit found that
compiler stderr in process.log was omitted from repair feedback. It was stopped
and remains engineering-only. Dev04 includes the actual compiler diagnostics
and restarts all tasks with fresh banks; only this clean cohort is compared.

The upstream optional GPU report at `vendor/algo-sol-modeling/...` is absent in
this checkout. The released database header/footer and JSON are supplied; its
absence is logged rather than filled with invented knowledge.

Only a small single-run pilot is authorized here; formal Codex batches remain
deferred. Results must distinguish new candidate correctness from seed fallback.
