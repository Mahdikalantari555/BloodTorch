# BloodTorch

<p align="center"><img src="docs/assets/bloodtorch-mascot.png" alt="BloodTorch mascot: a blood drop holding up a torch flame" width="220"></p>

<p align="center"><a href="https://github.com/Mahdikalantari555/BloodTorch/actions/workflows/ci.yml"><img src="https://github.com/Mahdikalantari555/BloodTorch/actions/workflows/ci.yml/badge.svg" alt="CI"></a></p>

**A small, CPU-first tensor runtime with reverse-mode autograd, written
entirely in [Blood](https://github.com/anomalyco/blood).**

<p align="center"><img src="docs/assets/bloodtorch-transformer-demo.gif" alt="Tiny transformer LM training in BloodTorch: loss 4.646 to 0.000387 in 200 steps" width="720"></p>

BloodTorch is for the regime where Python framework overhead is the product
problem: tiny models, batch-1 online updates, recurrent/JEPA workloads,
agent decode steps, fast startup, and a single small native binary. It is
not a PyTorch replacement for large GEMMs, GPUs, pretrained checkpoints, or
thousands of operators.

> **Status: 0.1.0, pre-alpha.** The API can change. Blood itself is pinned
> to **0.0.25** because Blood has no backward-compatibility guarantee before
> 1.0. Licensed under **MIT + NO CLAUDE (MITNC-1.0)** — MIT-style rights
> for everyone except the Excluded Parties named in `LICENSE`. It is
> source-available, not OSI open source; read the license before reuse.

## Why it exists

PyTorch is excellent at large, batched, accelerated compute. BloodTorch
explores the opposite corner:

- no Python interpreter or dispatcher in the training loop;
- an arena tape: tensors are integer ids, each op appends one node, and
  backward walks the tape in reverse;
- persistent parameters and optimizer state across steps, with activation
  buffers recycled through a small pool;
- capability-scoped Blood code: the package declares only
  `[.Env, .Stdio, .Scheduler]` — no network and no filesystem access;
- recurrent/JEPA centrepieces (fused minGRU, SIGReg, RMSNorm+matvec)
  instead of a transformer-first design. Attention exists as a composition
  of tape ops (single-head, causal-capable), not as a fused op.

## Honest performance summary

Measured on 2026-12-29 on an idle 4-vCPU AMD EPYC 9D25 VM against
PyTorch 2.16.0+cpu, one thread, 5 interleaved rounds (median + range of
round medians). Full method, caveats, and raw output are in
[`docs/benchmark-results/2026-12-29-amd-epyc-9d25.md`](docs/benchmark-results/2026-12-29-amd-epyc-9d25.md).
Absolute numbers on this shared VM drift between days on both sides;
the interleaved ratios are the trustworthy part.

| Metric | BloodTorch | PyTorch CPU | Reading |
|---|---:|---:|---|
| Tiny graph build + backward | **0.86 µs/graph** | 43.6 µs/graph | ~51× lower dispatch overhead |
| Startup | **~1.2 ms** | ~2.1 s `import torch` | native binary vs Python stack |
| Binary / installed size | **643 KB** | ~858 MB package | different species |
| RSS (hello / import) | **12.5 MB** | 214 MB | ~17× less |
| Matmul 256² / 512² | 25.6 / 28.5 GFLOPS | 48.2 / 49.3 GFLOPS | PyTorch/oneDNN ~1.9× / ~1.7× faster |
| Matvec 320² / 512² | 2.68 / 2.72 GMAC/s | 10.1 / 9.47 GMAC/s | PyTorch/oneDNN ~3.8× / ~3.5× faster |
| MLP train step b16 | 2.31 ms | 0.99 ms | PyTorch ~2.3× faster |
| Online minGRU d192 update (fused vs eager) | 0.357 ms | 0.248 ms | PyTorch ~1.4× faster |
| Transformer train step seq32 d64 2-layer | 4.75 ms | 3.05 ms | PyTorch ~1.6× faster |
| BloodJEPA MLP step b256 768→1536×3→1024 (2026-12-30) | 249.8 ms native+parallel | 230.4 ms @2 threads, 277.3 @1, 359.7 @4 | see [report](docs/benchmark-results/2026-12-30-jepa-mlp.md); was 1289 ms before SIMD/packed/parallel kernels |

Both halves matter: BloodTorch wins overhead, startup, footprint, and
capability scope; PyTorch currently wins raw compute kernels by roughly
1.4–3.8× on the measured workloads. That gap was 2–12× in the
2026-12-28 comparison
([report](docs/benchmark-results/2026-12-28-amd-epyc-9d25.md)); the
register-blocked kernels (matmul **1.5–1.8×** over plain ikj, matvec
~**1.35×**, transpose-free backward kernels) closed roughly half to
two-thirds of it. The widest remaining gap is matvec; the next compute
levers are packed matvec/matmul microkernels and parallel backward, not
pretending the gap is already closed.

## Quick start

BloodTorch currently targets the platforms supported by Blood 0.0.25:
macOS 15+ on Apple Silicon, Linux x86-64, and Linux arm64. Linux needs
glibc 2.27+ and Clang 16+; macOS needs Xcode Command Line Tools.

Install the pinned Blood toolchain with Blood's official installer:

```sh
curl -fsSLO https://github.com/anomalyco/blood/raw/v0.0.25/tools/install/install.sh
sh install.sh --version 0.0.25
export PATH="$HOME/.blood/bin:$PATH"
blood --version
```

Then build, test, and run the deterministic example:

```sh
./scripts/test.sh
./bloodtorch hello
./bloodtorch example
./bloodtorch example-transformer
./bloodtorch bench-quick
```

Expected example shape (exact loss should be stable for the pinned
toolchain and seeds):

```text
example,mlp,first_loss=1.748386,last_loss=0.017608,params=387
example,transformer,first_loss=4.646002,last_loss=0.000387,params=92480,steps=200
```

CLI output currently goes to stderr because the Blood standard library's
simple line-output API is `Stdio.eprintln`; scripts in this repo capture it
explicitly.

## What is implemented

- f32, contiguous, row-major CPU tensors addressed by `u64` ids on a `Tape`.
- Reverse-mode autograd over an arena tape.
- 25 tape ops: matmul, matvec, add, sub, mul, div, add_bias, relu, gelu,
  silu, sigmoid, exp, log, sqrt, tanh, softmax, rmsnorm, layernorm,
  embedding, cross_entropy, sum, scale, transpose, fused minGRU, and fused
  RMSNorm+matvec. Elementwise binary ops broadcast in 2D. Compositions on
  top: single-head causal-capable `attention`, `mean`, and `mse`. SIGReg is
  provided as a fused kernel/workspace API.
- A tiny causal transformer LM example (`example-transformer`): 92,480
  parameters, two pre-norm blocks, loss 4.646 -> 0.0004 in 200 steps.
- Persistent `Module`: parameters, buffers, tape arena, and Adam state
  survive across steps.
- SGD, Adam, and AdamW with global-norm grad clipping (β₁=0.9,
  β₂=0.999, ε=1e-8; learning rate per call).
- BTNS1 checkpoints with magic, version, shapes, raw f32 bits, and CRC-32.
  Loading validates before mutating parameters. The BTNS magic is retained
  from the prototype for checkpoint compatibility.
- 14 Blood tests, including numeric gradchecks, fused-vs-unfused gradient
  agreement, persistent-module training, and checkpoint corruption
  rejection.

## What is not implemented

- No GPU, distributed training, quantization, mixed precision, or
  `torch.compile`-style graph compiler.
- Broadcasting is 2D only; no views/aliasing (transpose copies),
  sparse tensors, or dtype polymorphism. Transpose copies.
- No fused or multi-head attention op; attention is a single-head
  composition of tape ops, so it pays per-op dispatch.
- Shape and index validation is intentionally thin in the prototype:
  invalid shapes/indices can trap instead of returning a typed error.
  Treat ids and shapes as a trusted, programmer-checked API for now.
- Checkpoint tensor names are stored and count-checked, but loading is by
  registration order and does not yet verify that names match.
- No stable public API guarantee before 1.0.

## Repository map

```text
src/kernels.blood       dense f32 kernels + SIGReg
src/tensor.blood        Tape, Tensor, Node, ops, backward, SGD/Adam
src/module.blood        persistent Module + BTNS1 checkpoints
src/main.blood          CLI, deterministic example, benchmark harness
src/*_tests.blood       Blood test suite (14 tests)
scripts/test.sh         check + release tests + build + smoke tests
scripts/bench.sh        standard hardware report (quick or full)
docs/architecture.md    design and invariants
docs/api.md             public API reference
docs/development.md     contributing code, adding ops, gradchecks
docs/hardware-testing.md  how to test/report on new hardware
docs/benchmarks.md      benchmark method and interpretation
docs/checkpoint-format.md BTNS1 byte layout
examples/README.md      runnable example and code walkthrough
```

## Test on your hardware

Public hardware reports are a first-class contribution. Run:

```sh
./scripts/bench.sh quick
```

It writes `benchmark-report.md` with OS, CPU, RAM, compiler versions,
commit (when available), test/example smoke output, and benchmark lines.
Review it for private hostnames or paths, then attach it to a
**Hardware report** issue. See
[`docs/hardware-testing.md`](docs/hardware-testing.md).

## Contributing

Start with [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`docs/development.md`](docs/development.md). The house rule is simple:
smallest complete change, reuse before writing, no abstraction nobody asked
for — and never delete validation, error handling, security checks, or
tests for non-trivial logic to make a diff smaller.

## Roadmap

See [`docs/roadmap.md`](docs/roadmap.md). Near-term priorities are public
hardware coverage, packed GEMM/matvec microkernels, parallel backward,
shape/error hardening, and a deliberate Blood toolchain upgrade path.

## License

**MIT + NO CLAUDE License (MITNC-1.0)**, SPDX `LicenseRef-MITNC-1.0` — see
[`LICENSE`](LICENSE). MIT-style permission for everyone except the
Excluded Parties defined there (Anthropic, its affiliates, personnel acting
for it, and its AI systems/crawlers), with an express text-and-data-mining
opt-out. This is a source-available license, not OSI-approved open source,
and GitHub will display it as a custom license. Commercial use, forks, and
resale are permitted for non-Excluded Parties.
