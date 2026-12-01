# KernelRelay

**Retrieval-guided, agent-assisted CUDA kernel adaptation and optimization.**

KernelRelay explores whether an optimization agent can reuse both an existing
kernel implementation and the measured history of earlier optimization attempts
when adapting to a new tensor shape or memory layout. The prototype combines
specialized agent roles with a separate compiler, correctness evaluator, and
GPU benchmark harness.

This is a research prototype for **GPU compute kernels**. It does not implement
Linux kernel modules, device drivers, or operating-system kernel changes.

## How it works

1. Describe the target operation, tensor layout, and numerical contract.
2. Retrieve a compatible implementation as a starting point.
3. Compile and evaluate the candidate on an NVIDIA GPU.
4. Retrieve relevant source-task optimization history, including failed edits.
5. Have profiler, planner, coder, and tester roles propose and review an edit.
6. Preserve the best valid candidate and independently validate it at the end.

The implementation separates agent suggestions from measured correctness and
performance. A failed candidate receives no performance score, and an interrupted
search can retain an earlier valid implementation. Historical evidence comes from
source tasks; target runs do not add to one another's retrieval banks.

## Code guide

| Component | Implementation |
| --- | --- |
| Agent controller and GPU transport | [run.py](run.py) |
| Implementation and experience retrieval | [memory.py](memory.py) |
| Specialized role adapters | [roles.py](roles.py) |
| Model transport and token accounting | [model_client.py](model_client.py) |
| CUDA compilation, caching, and paired timing | [evaluation/evaluate.py](evaluation/evaluate.py) |
| Independent numerical validation and CUDA graph timing | [evaluation/driver.cu](evaluation/driver.cu) |
| RMSNorm and SiLU task contracts and CUDA sources | [tasks/](tasks/) |
| Astra-aligned experiments and optional critic/rebuttal stage | [astra_trial/](astra_trial/) |
| Adapter for the upstream KernelBlaster controller | [kernelblaster_trial/](kernelblaster_trial/) |

KernelRelay builds on Astra's role prompts and CUDA examples, and KernelBlaster's
optimization/state schemas. The retrieval policy, orchestration, task adaptations,
independent evaluator, and reporting connect those components into this workflow.
The upstream code is kept under `vendor/`; see [THIRD_PARTY.md](THIRD_PARTY.md)
for revisions, licenses, and the boundary between upstream and adapted code.

## Quick start: CPU checks

Use Python 3.10 or newer on macOS or Linux. The core controller and its CPU tests
use the Python standard library; no model endpoint or GPU is needed for these tests.

```bash
python3 scripts/check.py
python3 run.py --help
```

The test runner exercises retrieval, source/target isolation, failure handling,
budget stops, reporting, compile-cache integrity, and the optional debate control
flow. Test doubles are used for model calls and GPU timings; they are not
experimental measurements.

## Run a CUDA evaluation

The standalone evaluator was developed on an RTX A6000 (`sm_86`) with CUDA 12.9.
Use a Linux GPU host with that CUDA toolkit installed. It requires no PyTorch.
The current compile flags target `sm_86`; adjust and revalidate them for another
GPU architecture. Copy the repository to that host, then run:

```bash
python3 evaluation/evaluate.py \
  --task rms_strided \
  --candidate tasks/baselines/rms.cu \
  --output results/example \
  --phase heldout
```

Add `--profile` for Nsight Compute diagnostics. The evaluator checks independent
input distributions, input immutability, auxiliary outputs, and padding before
timing valid kernels. See [evaluation/README.md](evaluation/README.md).

## Run an agent experiment

The controller runs locally and invokes the evaluator over SSH. Copy the repository
to the GPU host first, configure SSH access, and provide an OpenAI-compatible model
endpoint that returns token usage and JSON responses. Supply any required key via
`KERNELRELAY_API_KEY`; credentials are not included in the repository.

```bash
python3 run.py \
  --task rms_strided --variant M1 --start shared \
  --host user@gpu-host --remote-root /path/to/kernelrelay \
  --provider http --model YOUR_MODEL \
  --base-url http://127.0.0.1:18080/v1 \
  --output results/my-first-run \
  --candidates 3 --tokens 60000 --seconds 600
```

For historical-experience retrieval, choose `--variant M2` and supply a source-only
bank with `--bank`. The packaged development bank is
`results/qwen-source-bank-dev01/experience_bank.json`. `M2-random` selects compatible
random history; `S1` and `S2` use a single agent. See [research/protocol.md](research/protocol.md)
for the experimental conditions and budget definitions.

Use a separate model server or coordinate generation and timing so model inference
does not overlap GPU measurement. Generated CUDA is compiled and executed; use a
dedicated experimental environment.

The additional Astra/SGLang and KernelBlaster adapters require their own GPU
environment and dependencies. Their scripts are retained as research extensions;
the standard-library quick start above covers the standalone workflow.

## Recorded experiments

The [development pilot](reports/qwen-development-pilot/results.md) contains
32 target runs across four tasks, using Qwen3-Coder-30B-A3B-Instruct Q4_K_M and an
RTX A6000. It compares implementation reuse, experience retrieval, and specialized
versus single-agent control. A separate
[Astra-aligned pilot](reports/astra-qwen-dev02/results.md) covers RMSNorm,
SiLU, and attention-state merging.

These are small development studies with one optimization run per condition.
The results are mixed and do not establish a universal benefit from retrieval or
multiple agents. The standalone reference is an adapted CUDA implementation, not
production SGLang; the two studies have different contracts and should not be pooled.
Timings measure kernel execution, not end-to-end model serving.

This source release includes code, tests, source banks needed by tests, and compact
recorded reports. Model weights, compiled artifacts, and full per-call experiment
logs are omitted. Machine-specific paths were replaced with placeholders.
See [PACKAGING.md](PACKAGING.md) for what changed in this shareable snapshot.
