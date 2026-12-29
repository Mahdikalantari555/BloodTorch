# Benchmarks

BloodTorch benchmarks exist to keep the project honest. The headline is
not "faster than PyTorch"; it is a map of where a tiny native runtime wins
(dispatch, startup, footprint, capability scope) and where mature kernel
libraries still win (raw GEMM/matvec compute).

## Commands

```sh
./bloodtorch bench-quick    # matvec 192/320/512, matmul 1024^2, dispatch, online update
./bloodtorch bench-focused  # training steps, fused vs unfused, SIGReg, RMSNorm+matvec
./bloodtorch bench          # full suite
./scripts/bench.sh quick    # standard hardware report file
./scripts/bench.sh full
```

Legacy aliases: `bench5` = `bench-quick`, `bench2` = `bench-focused`.

## Method

Each benchmark warms up implicitly through repeated samples, takes 5
samples, and reports the median milliseconds per call. Shapes and seeds are
fixed in `src/main.blood`. Output lines are CSV-like:

```text
bench,<name>,<median_ms>,<throughput or unit> sink=<value>
```

The sink value proves the work was not optimized away and should be stable
across runs on the same toolchain.

Rules for published comparisons:

- same shapes, dtype, thread count, and repetitions on both sides;
- interleave A/B rounds on noisy or shared machines;
- report medians and ranges, not best runs;
- state CPU model, core/quota limits, OS, compiler/toolchain versions, and
  background load;
- separate dispatch/startup/footprint claims from compute-kernel claims;
- keep negative results in the report.

## Reference result

The current reference comparison against PyTorch 2.16.0+cpu is the
2026-12-29 head-to-head with the register-blocked kernels, measured on
an idle machine in 5 interleaved rounds (median + range of round
medians):
[`benchmark-results/2026-12-29-amd-epyc-9d25.md`](benchmark-results/2026-12-29-amd-epyc-9d25.md).
Summary: ~51× lower tiny-graph dispatch (0.86 vs 43.6 µs/graph),
~1.2 ms startup (vs 2.1 s `import torch`), 643,112-byte binary, ~17×
less RSS — and PyTorch/oneDNN compute kernels 1.4–3.8× faster
(matmul 256²/512² 1.9×/1.7×, matvec 320²/512² 3.8×/3.5×, MLP step
2.3×, online minGRU update 1.4×, transformer step 1.6×). Absolute
numbers on this shared VM vary between days on both sides; the
interleaved ratios within a session are the trustworthy part.

The earlier 2026-12-28 comparison (pre-register-blocking, contended VM,
compute gap 2–12×) is kept as history in
[`benchmark-results/2026-12-28-amd-epyc-9d25.md`](benchmark-results/2026-12-28-amd-epyc-9d25.md).

## Kernel lab results (2026-12-28)

Register-blocked kernels vs the previous plain kernels, reference VM
(4 shared vCPUs, AMD EPYC 9D25, Blood 0.0.22, single thread, median of 5).
The machine is shared, so treat absolutes as ±30%; variants were measured
back-to-back in one process.

| Kernel | Before | After | Ratio |
|---|---:|---:|---:|
| matmul 64² | 13.0 GFLOPS | 21.7 GFLOPS | 1.7× |
| matmul 128² | 18.8 GFLOPS | 32.4 GFLOPS | 1.7× |
| matmul 256² | 27.3 GFLOPS | 46.9 GFLOPS | 1.7× |
| matmul 512² | 26.9 GFLOPS | 47.1 GFLOPS | 1.8× |
| matmul 1024² | 23.5 GFLOPS | 55.0 GFLOPS | 2.3× |
| matvec 192–1024 | 2.6 GMAC/s | ~3.5 GMAC/s | ~1.35× |

Interleaved old-binary vs new-binary round under load: MLP train step
1.46× faster, fused minGRU step 2.9×, SIGReg fused 2.1×, online d192
update 1.26×. N-column cache blocking was measured and rejected
(~4 GFLOPS; variable bounds block vectorization). The fresh PyTorch
head-to-head with these kernels is the 2026-12-29 reference result
above: compute gap 1.4–3.8×, down from 2–12×.

## MVP benchmark (Blood 0.0.25, 2026-12-28)

Reference VM (4 shared vCPUs, AMD EPYC 9D25), single thread unless noted,
median of 5. Shared machine: absolutes ±30%, and day-to-day absolute
drift on this VM is real (the 2026-12-29 session measured slower
absolutes on both Blood and PyTorch sides) — compare ratios within a
session, not absolutes across days.

| Workload | Result |
|---|---:|
| matmul 64² / 128² / 256² / 512² | 19.8 / 30.4 / 40.0 / 44.6 GFLOPS |
| matmul 1024² (par4) | 33.6 GFLOPS (46.5 par4) |
| matmul 256² / 512² par4 | 120.9 / 128.7 GFLOPS |
| matvec 192 / 320 / 512 / 1024 | 4.16 / 3.84 / 4.18 / 4.16 GMAC/s |
| tiny graph dispatch | 0.52-0.55 µs/graph |
| MLP train step b16 (Module) | 1.47 ms/step |
| fused minGRU step b16 d192 | 0.84 ms/step |
| online update d192 (Module fused) | 0.23 ms/update |
| SIGReg fused b64 k128 dirs64 | 0.40 ms/loss+grad |
| transformer train step seq32 d64 2-layer | 3.09 ms/step |
| transformer example (92k params, 200 steps) | loss 4.646 -> 0.0004, ~0.59 s wall |

## Adding a benchmark

Add the shape that represents a real workload, not the shape that flatters
a kernel. Include an unfused/reference variant when claiming a fusion win.
If a benchmark needs a new CLI mode, justify why `bench-quick`,
`bench-focused`, or `bench` cannot carry it.
