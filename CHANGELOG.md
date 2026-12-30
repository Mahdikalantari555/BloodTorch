# Changelog

All notable changes to BloodTorch will be documented here. The project uses
semantic versioning once public releases begin, with the pre-1.0 caveat that
minor releases may break the API.

## [Unreleased]

- BloodJEPA heavy MLP step (768→1536×3→1024, batch 256, fwd+bwd+Adam)
  optimized from 1289 ms/step to 249.8 ms/step median (native build,
  parallel Tasks; 5 interleaved rounds, quota-limited VM), vs PyTorch
  CPU 230.4 ms at its best thread count here (2), 277.3 at 1 thread,
  359.7 at 4. Pure-Blood changes: register-blocked SIMD GEMM with
  packed B panels and parallel row-blocks, backward via blocked
  transpose + accumulating GEMM, vector exp/tanh, fused
  `add_bias_gelu`/`mse`, SIMD Adam (49.5 → ~5 ms). Breaking:
  `Tape.matmul`/`attention`/`backward` and `Module.step_*` now need
  `std.tasks.Tasks` (provide `PoolTasks` or `Tasks.Deterministic`).
  17/17 tests. See `docs/benchmark-results/2026-12-30-jepa-mlp.md`.

- Fresh PyTorch CPU head-to-head with the register-blocked kernels
  (2026-12-29, idle reference VM, 5 interleaved rounds): dispatch
  ~51× lower (0.86 vs 43.6 µs/graph), startup ~1.2 ms vs ~2.1 s,
  RSS ~17× less; PyTorch/oneDNN compute kernels 1.4–3.8× faster
  (down from 2–12× on 2026-12-28). See
  `docs/benchmark-results/2026-12-29-amd-epyc-9d25.md`.

## [0.1.0] - 2026-12-28

Initial BloodTorch release, derived from the bloodtensor prototype:

- f32 contiguous CPU tensors and arena-tape reverse-mode autograd.
- 25 tape ops, including fused minGRU and fused RMSNorm+matvec, 2D
  broadcasting elementwise sub/div, and exp/log/sqrt/tanh. Compositions on
  top: single-head causal attention, mean, and MSE.
- Tiny causal transformer LM example: 92,480 parameters, two pre-norm
  blocks, loss 4.646 -> 0.0004 in 200 steps.
- Persistent `Module`, SGD, Adam, and AdamW with global-norm grad clipping.
- BTNS1 checkpoints with CRC-32, validated before mutating parameters.
- SIGReg fused kernel with reusable workspace.
- Register-blocked fast kernels: 6-row×2-k matmul (1.5–1.8× plain ikj at
  64²–1024² on the reference VM), transpose-free A^T@B and A@B^T backward
  kernels, 4-row matvec (~1.35×), and unit-stride matvec-transpose
  accumulation. Parallel matmul chunks use the fast kernel too.
- 14 Blood tests, including numeric gradchecks, kernel agreement on
  remainder shapes, fused-vs-unfused gradient agreement, persistent-module
  training, and checkpoint corruption rejection.
- Honest PyTorch CPU comparison: large dispatch/startup/footprint wins;
  raw compute kernels still behind oneDNN. See `docs/benchmarks.md`.
- Vision document: layered scope for a complete PyTorch replacement,
  current gaps, and phase exit criteria (`docs/vision.md`).
- MIT + NO CLAUDE License (MITNC-1.0).
- Public repository infrastructure: contribution guide, code of conduct,
  security policy, issue/PR templates, and hardware-report workflow.
  CI runs on Linux x86-64/ARM64 and macOS arm64; a manual benchmark
  workflow produces hardware reports as artifacts.
- Documentation for architecture, API, development, hardware testing,
  benchmarks, checkpoint format, releasing, and roadmap.
- `scripts/test.sh` for check + release tests + build + smoke tests.
- `scripts/bench.sh` for a standard quick/full hardware report.
- CLI commands: `hello`, `example`, `example-transformer`, `bench-quick`,
  `bench-focused`, `bench`, `version`, and `help`. Unknown commands fail
  with exit 2 instead of running the full benchmark.
- Pinned Blood toolchain 0.0.25 (upgraded from 0.0.22 during development;
  check, tests, example, and benchmarks re-verified, no source changes
  needed).
- Renamed the prototype package/namespace from `bloodtensor` to
  `bloodtorch`. BTNS1 checkpoint magic is intentionally unchanged.
