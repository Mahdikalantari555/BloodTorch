# Roadmap

BloodTorch's ambition is a complete PyTorch replacement in one Blood
binary. The layered scope, current gaps, and phase exit criteria live in
[vision.md](vision.md). This roadmap tracks the near-term work; phases
0.2-1.0 are defined there.

## Now: public infrastructure

- [x] License: MIT + NO CLAUDE (MITNC-1.0).
- [x] Public repository created; CI on Linux x86-64/ARM64 and macOS
      arm64.
- [ ] Collect hardware reports from ARM Linux, Apple Silicon, older
      x86-64, and many-core machines.
- [ ] Decide the PyTorch-compatibility stance: familiar names only, or a
      deliberate compatibility layer later.

## Compute kernels

- [x] Register-blocked GEMM/matvec kernels (6-row×2-k matmul, 4-row
      matvec, transpose-free backward forms), measured at 64²–1024².
- [ ] Packed B-panel GEMM microkernel on top of the register block,
      with before/after results at 64²–1024² and non-square shapes.
- [ ] Fresh PyTorch head-to-head with the fast kernels.
- [ ] Parallel backward above a measured size threshold; thread count
      from the scheduler instead of fixed par4.
- [ ] Multi-buffer pool: more than one recycled buffer per size for
      recurrent unrolls with repeated shapes.

## API hardening

- [ ] Typed shape/index errors or a checked API layer that does not tax
      the hot path.
- [ ] Checkpoint name verification; optional optimizer-state storage.
- [x] AdamW + global-norm grad clipping; 2D broadcasting with backward
      reduction gradchecks; sub/div/exp/log/sqrt/tanh; causal attention
      composition; tiny transformer LM example (92k params).
- [ ] Adam hyperparameters (β, ε) without breaking the simple
      `step_adam(loss, lr)` path.

## Toolchain

- [x] Blood upgrade 0.0.22 -> 0.0.25: pin bump, full tests,
      example loss check, benchmark comparison, migration notes.
- [ ] Windows claim only after a real Windows build/test/report exists.

## Later phases (see vision.md)

- 0.2 tensor completeness: N-d, views, indexing, conv, dropout.
- 0.3 training system: module library, schedules, Muon, BPE, datasets,
  resumable checkpoints.
- 0.4 interop/inference: SafeTensors/GGUF/HF, KV cache, quantization,
  LoRA, serving.
- 0.5 compilation + GPU backends; 0.6 parallel training; 1.0 verified
  replacement claim.
