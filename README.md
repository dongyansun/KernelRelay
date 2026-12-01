# KernelRelay

Agent-assisted CUDA kernel optimization. A profiler, planner, coder, and tester
work together to adapt RMSNorm and SiLU kernels to new shapes and memory layouts.
The workflow retrieves existing implementations and prior optimization attempts,
then compiles, checks, and benchmarks each candidate independently.

## Code

- `run.py`: optimization loop and remote GPU execution.
- `roles.py`, `model_client.py`, `memory.py`: agent prompts, model calls, and retrieval.
- `evaluation/`: CUDA compilation, numerical validation, and timing.
- `kernels/`: CUDA implementations, input specifications, and an example retrieval bank.
- `third_party/`: the upstream prompts and two data types used by the workflow, with licenses.

## Run

Requires Python 3.10+, SSH/SCP, a Linux NVIDIA GPU host, and an OpenAI-compatible
model endpoint supporting JSON responses and token-usage reporting. The Python
code uses the standard library; no pip installation is required.

The evaluator is configured for CUDA 12.9 at `/usr/local/cuda-12.9` and an RTX A6000
(`sm_86`). Adjust the toolkit paths and architecture in `evaluation/evaluate.py`
for other hardware. Copy this repository to the GPU host before starting.

Check the command-line interface locally:

```sh
python3 run.py --help
```

Validate and time a baseline on the GPU host:

```sh
python3 evaluation/evaluate.py \
  --task rms_strided --candidate kernels/baselines/rms.cu \
  --output results/baseline --phase heldout
```

Start an optimization from the local machine, replacing the host, remote path,
model, and endpoint with your setup:

```sh
python3 run.py \
  --task rms_strided --variant M2 --start full \
  --bank kernels/experience_bank.json \
  --host user@gpu-host --remote-root /path/to/KernelRelay \
  --provider http --model YOUR_MODEL --base-url http://localhost:18080/v1 \
  --output results/run1 --candidates 3 --tokens 60000 --seconds 600
```

Set `KERNELRELAY_API_KEY` in the environment if your endpoint requires a key.
Use `--variant M1` without `--bank` to run without historical-experience retrieval.
Each run saves candidate code, validation results, timings, and model responses
under its output directory. Generated CUDA is compiled and executed; use a dedicated
experimental environment and avoid overlapping model inference with GPU timing.

See [THIRD_PARTY.md](THIRD_PARTY.md) for upstream attribution.
