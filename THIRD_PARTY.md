# Third-party code and attribution

## Astra

- Repository: https://github.com/Anjiang-Wei/Astra
- Pinned revision: `34380e20a6714794202c0079d397b00c1b71b6f2`
- Upstream declares Apache License 2.0 in its README.
- A copy of the declared Apache-2.0 license text is provided at `vendor/Astra/LICENSE`.
- Retained source: `vendor/Astra/` (prompts, optimizer, and CUDA/test examples).
- Adaptations: `roles.py` translates role instructions to the KernelRelay tool
  contract; CUDA source and baseline adapters in `tasks/` change launch interfaces,
  layouts, and output contracts. Details are in `tasks/provenance.json`.
- The standalone controller does not reproduce the complete upstream orchestrator.

## KernelBlaster

- Repository: https://github.com/NVlabs/KernelBlaster
- Pinned revision: `84237f91a391971e566cd9066bfb7e9514e957ee`
- License: Apache-2.0; retained at `vendor/KernelBlaster/LICENSE`.
- Copyright: NVIDIA CORPORATION & AFFILIATES, as noted in the upstream files.
- The core workflow imports the released optimization/state schemas through
  `memory.py`. The optional `kernelblaster_trial/` adapter uses the upstream
  controller; `extensions/kernelblaster_prior/` adapts released expert rules.
- Vendored source is unchanged; optional upstream figures, Docker assets and
  deployment scripts are omitted from this source snapshot.

Upstream copyright notices and license terms remain applicable to their files and
derivatives. This release does not assign a new blanket license to the remaining
research code.
