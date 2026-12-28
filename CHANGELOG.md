# Changelog

All notable changes to BloodTorch will be documented here. The project uses
semantic versioning once public releases begin, with the pre-1.0 caveat that
minor releases may break the API.

## [Unreleased]

### Changed

- Upgraded pinned Blood toolchain 0.0.22 -> 0.0.25 (check, 11/11 tests,
  example and benchmarks re-verified; no source changes needed).

### Added

- Broadcasting elementwise sub/div (2D), exp/log/sqrt/tanh, mean, MSE,
  causal single-head attention composition, AdamW, global-norm grad
  clipping, and a tiny transformer LM example (92k params, loss
  4.646 -> 0.0004 in 200 steps). Tests 14/14.
- Vision document: layered scope for a complete PyTorch replacement,
  current gaps, and phase exit criteria (docs/vision.md).

- Register-blocked fast kernels: 6-row×2-k matmul (1.5–1.8× plain ikj at
  64²–1024² on the reference VM), transpose-free A^T@B and A@B^T backward
  kernels, 4-row matvec (~1.35×), and unit-stride matvec-transpose
  accumulation. Parallel matmul chunks use the fast kernel too.
- Kernel agreement tests on remainder shapes (11 tests total).
- MIT + NO CLAUDE License (MITNC-1.0).
- Public repository infrastructure: contribution guide, code of conduct,
  security policy, issue/PR templates, CI, and hardware-report workflow.
- Documentation for architecture, API, development, hardware testing,
  benchmarks, checkpoint format, releasing, and roadmap.
- `scripts/test.sh` for check + release tests + build + smoke tests.
- `scripts/bench.sh` for a standard quick/full hardware report.
- CLI commands: `hello`, `example`, `bench-quick`, `bench-focused`,
  `bench`, `version`, and `help`. Unknown commands now fail with exit 2
  instead of running the full benchmark.

### Changed

- Renamed the prototype package/namespace from `bloodtensor` to
  `bloodtorch`. BTNS1 checkpoint magic is intentionally unchanged.

## [0.1.0] - 2026-12-28

Initial BloodTorch release candidate, derived from the bloodtensor
prototype:

- f32 contiguous CPU tensors and arena-tape reverse-mode autograd.
- 18 tape ops, including fused minGRU and fused RMSNorm+matvec.
- Persistent `Module`, SGD, Adam, and BTNS1 checkpoints.
- SIGReg fused kernel with reusable workspace.
- 11 Blood tests, including numeric gradchecks and checkpoint corruption
  rejection.
- Honest PyTorch CPU comparison: large dispatch/startup/footprint wins;
  raw compute kernels still behind oneDNN by roughly 2–12× on the measured
  machine.
