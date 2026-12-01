# Shareable source snapshot

Prepared from the existing KernelRelay research workspace on December 1, 2026.
The standalone evaluator, CUDA driver, Astra-aligned evaluator, and task catalog
were checked against the GPU-server copies and had identical SHA-256 hashes
before packaging.

Changes for this release:

- Added a repository overview, code guide, runnable CPU check entry point, and
  explicit upstream attribution.
- Replaced personal machine paths and the private GPU hostname with placeholders.
- Preserved the research source in a separate copy; original files were not edited.
- Omitted model weights, compiled binaries, environment installation logs,
  operational state, and raw model request/response logs.
- Retained compact reports and the source banks required by the CPU suites.
  Reports retain the original numerical measurements; paths may be placeholders.
- Updated the packaged source-bank hash in `results/qwen-pilot-20261105/freeze.json`
  after path sanitization, while retaining its original hash in a separate field.

`SOURCE_MANIFEST.json` records hashes of selected original source files before
packaging edits. It is a provenance record, not a checksum list for the modified
release. Some operational artifacts from that selection are omitted as noted above.

CPU validation: 49 tests passed across the controller, retrieval, reporting,
compile-cache, debate, and expert-prior suites. The separate Torch-dependent
contract tests require PyTorch and are not part of this dependency-free check.
GPU benchmarks and live model generation were not rerun for this packaging pass;
the published experimental tables are the previously recorded development runs.
