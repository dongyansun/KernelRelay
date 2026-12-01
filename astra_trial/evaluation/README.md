# Astra trial evaluation

This is a separate trusted evaluator for the pinned Astra public CUDA extensions. It does not change the earlier FP32 KernelRelay pilot or its frozen evaluator. All reported latency units are **microseconds**.

## Dependencies and provenance

The remote environment needs CUDA-enabled PyTorch, matching `sgl-kernel` compiled operators, Ninja, a C++ compiler, and a compatible NVCC. The evaluator imports the real installed `sgl_kernel` and records its version, API signature, module/source path and source hash. A missing API, failed import, unsupported BF16 device, compiler failure, or runtime failure is reported; there is no substitute baseline. Set `CUDA_HOME`, `TORCH_CUDA_ARCH_LIST=8.6`, and (if needed) `MAX_JOBS=2` for the RTX A6000 installation. No package installation is performed by this code.

Public sources and test scripts are under `../../vendor/Astra/test`, pinned at commit `34380e20a6714794202c0079d397b00c1b71b6f2`. Their README declares Apache-2.0. The original sources are compiled unchanged when `--fixture` is used. The harness records source and test-script hashes and hashes its extension binary. The separate deterministic RMS contract repair is documented in `fixtures/provenance.json` and its small diff.

## Contracts and public-script differences

* **RMS:** FP32 input and residual `[B,D]`, weight `[D]`, epsilon `1e-5`, PDL disabled. Both input and residual must be updated under the default `sgl_full` contract. Original Astra v1 and ultimate leave residual unchanged; `public_correct` reports their input-only agreement, while `strict_correct` reports the complete state. Do not label the originals as fully SGL-compatible merely because their public input-only check passes. Both optimization arms use the identical deterministic repair `fixtures/rms_v1_sgl_contract.cu`; it is not an agent result.
* **SiLU:** contiguous FP16/BF16 `[B,2D]` concatenates activation and gate; the supplied `[B,D]` output is written and input is unchanged. Public shapes and broadcast-gate input generation are retained.
* **Merge:** FP16/BF16 values `[N,H,D]`, FP32 scores `[N,H]`, FP16/BF16 value output and FP32 score output. Scores are **base-2** log weights. Compute a common maximum shift, `exp2` weights, weighted values and `log2` normalizer. All four inputs remain unchanged.

The default merge timing preallocates outputs for both installed SGL and candidate, as required by this trial. Original Astra's script allocated SGL outputs inside the call while preallocating candidate outputs; `--merge-outputs public` exists only as an explicit reproduction diagnostic. The default trial does not use that asymmetric mode.

The full fixture suite is eight RMS FP32 cases, five SiLU cases in each of FP16/BF16, and five merge cases in each of FP16/BF16. The five-round trial selects declared source/target cases with `--case`; it does not silently run the whole suite per candidate.

## CLI and orchestrator interface

Run commands from `astra_trial` on the prepared remote environment:

```bash
# Original public fixture qualification, including full-state failure reports.
python evaluation/evaluate.py --family rms --fixture v1 --phase qualification --validate-only --output results/qualification/rms-v1
python evaluation/evaluate.py --family rms --fixture ultimate --phase qualification --validate-only --output results/qualification/rms-ultimate
python evaluation/evaluate.py --family silu --fixture v1 --phase qualification --validate-only --output results/qualification/silu-v1
python evaluation/evaluate.py --family silu --fixture ultimate --phase qualification --validate-only --output results/qualification/silu-ultimate
python evaluation/evaluate.py --family merge --fixture v1 --phase qualification --validate-only --output results/qualification/merge-v1
python evaluation/evaluate.py --family merge --fixture ultimate --phase qualification --validate-only --output results/qualification/merge-ultimate

# Common repaired RMS source qualification, then a target candidate measurement.
python evaluation/evaluate.py --family rms --source evaluation/fixtures/rms_v1_sgl_contract.cu --phase qualification --validate-only --output results/qualification/rms-repaired
python evaluation/evaluate.py --family rms --source candidate.cu --case rms-fp32-1024x8192 --phase search --order-seed 1001 --output results/example/candidate-01

# Fresh held-out inputs and three paired repetitions for final reporting.
python evaluation/evaluate.py --family merge --source candidate.cu --case merge-fp16-768x32x256 --phase heldout --timing-repeats 3 --order-seed 9011 --output results/example/final
```

The six declared case identifiers are:

| Family | Source case | Target case |
|---|---|---|
| RMS | `rms-fp32-128x4096` | `rms-fp32-1024x8192` |
| SiLU | `silu-fp16-16x4096` | `silu-fp16-32x8192` |
| Merge | `merge-fp16-512x40x128` | `merge-fp16-768x32x256` |

`result.json` is always written for caught errors, alongside partial progress and detailed error/build logs. Exit code 0 means evaluation completed (either valid or incorrect); exit code 1 means infrastructure/build/runtime exception. Read `status` and `correct`, not just the exit code. An externally killed or timed-out process requires the orchestrator to record a timeout, not a numerical failure.

Important result fields are `status`, `correct`, `public_correct`, `strict_correct`, `latency_us`, `baseline_latency_us`, `speedup`, `code_sha256`, `compile_seconds`, `environment`, `specification`, and `cases`. Each case stores all validation checks, raw repetition samples, timing order and per-case speedup. `compile_seconds` includes extension build/load time; extension cache identity and binary hash are explicit.

## Validation and timing

Qualification/search/held-out phases use distinct deterministic input seeds. `--seed` adds a run-specific offset without removing phase separation; held-out validation also varies its inputs across repetitions. The fixed full public suite retains shapes and tolerances. The trial additionally checks every output, immutable inputs, and a separate FP64 mathematical oracle. The oracle uses rounded FP32 residual addition for RMS. Held-out validation adds zero/cancellation RMS inputs, zero/large signed SiLU activations and independently varying gate rows, and common-shift/separated-score merge cases. These are stricter validation extensions, not a claim of byte-for-byte reproduction of the upstream RNG sequence.

Each timing repetition has 20 warmups and 100 individual CUDA-event samples. RMS clones are outside the timed interval, so each call receives the original values despite in-place mutation. Other families reuse input/output buffers. Candidate wrapper allocations/conversions are inside the measured call. This measures the API/extension operation with the public event method, not CUDA-graph replay or an isolated device-only instruction sequence.

Search defaults to one timing repetition. Held-out evaluation defaults to three paired repetitions. Candidate/reference order is deterministically shuffled using `--order-seed`; the orchestrator should vary that seed by run and evaluation. For each implementation, final case latency is the **median of the three per-repetition mean latencies**, and speedup is reference latency divided by candidate latency. Raw 100-sample lists and repetition means are retained. Across a multi-case suite only, top-level latency is the arithmetic mean of these case latencies. Use per-case latency for the one-case trial runs.

The evaluator takes the shared GPU evaluation lock. The orchestrator must also avoid concurrent model generation on the GPU during qualification and timing; the lock cannot control unrelated CUDA applications.

## Local checks

```bash
python -m unittest discover -s evaluation -p 'test_*.py' -v
```

These twelve CPU-only checks cover missing SGL dependency/API rejection, source/repair provenance hashes, independent gate-row generation, base-2 merge semantics and shift invariance, dtype-preserving SiLU, detecting the original RMS residual omission, accepting the repaired full-state contract, nonfinite rejection, and resetting RMS inputs before all 120 invocations. CUDA qualification must still run on the prepared remote environment before any model-generated trial is accepted.
