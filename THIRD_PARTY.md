# Attribution

- **Astra** ([source](https://github.com/Anjiang-Wei/Astra), revision `34380e20a6714794202c0079d397b00c1b71b6f2`): `third_party/astra_prompts.py` retains the upstream prompts. `roles.py` adapts their interfaces. The CUDA kernels in `kernels/` adapt Astra's RMSNorm and SiLU examples to standalone FP32 execution with explicit layouts and outputs. Astra declares Apache-2.0; its license text is in `third_party/LICENSE-Astra`.
- **KernelBlaster** ([source](https://github.com/NVlabs/KernelBlaster), revision `84237f91a391971e566cd9066bfb7e9514e957ee`): `third_party/kernelblaster_types.py` extracts the unchanged `StateProfile` and `OptimizationEntry` dataclasses from `agents/database.py`. Copyright NVIDIA CORPORATION & AFFILIATES; Apache-2.0, retained in `third_party/LICENSE-KernelBlaster`.

KernelRelay adds retrieval, workflow orchestration, task adaptations, and independent CUDA validation and timing. Upstream notices and license terms apply to their files and derivatives.
