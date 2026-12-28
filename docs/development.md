# Development Guide

## Toolchain

BloodTorch pins **Blood 0.0.25** in `workspace.blood`. Blood is pre-alpha
and changes without backward compatibility before 1.0, so the pin is part
of the product. A toolchain upgrade is its own PR: bump the pin, run the
full test/build/example/benchmark smoke suite, update docs and CI, and
report any API or performance movement separately from feature work.

Install the pinned toolchain using the README instructions. Then:

```sh
./scripts/test.sh
```

Equivalent manual commands:

```sh
cd src
blood check
blood test --release
blood build --release -o ../bloodtorch
cd ..
./bloodtorch hello
./bloodtorch example
```

`blood lint` currently reports `unwired_export` warnings for public library
APIs that only tests and downstream users call (checkpointing, embedding,
layernorm, softmax, SIGReg reference). Treat new lint warnings as review
items; do not delete a public op merely to silence that warning.

## Code discipline

Read the touched code first. Make the smallest complete change. Reuse
before writing. Prefer stdlib/platform before dependencies. Delete before
adding. Do not add abstraction, configuration, or compatibility layers
nobody asked for.

That discipline never licenses cutting validation, error handling,
security checks, or tests for non-trivial logic. If the small change is
unsafe, write the safe change and explain why it is bigger.

## Adding an op

1. **Justify it with a workload.** Name the model shape, batch size, and
   why existing ops are too slow or cannot express it.
2. **Allocate the next op code** in `src/tensor.blood`. Never renumber
   existing op codes in a patch release; checkpoint files do not store op
   codes, but downstream code may.
3. **Write forward** as a `Tape.<op>` method. Read shapes explicitly,
   allocate output through `Tape.alloc`/`alloc_raw`, and append exactly one
   node (plus documented saved tensors for a fused op).
4. **Write backward** in `Tape.backward`. Accumulate into input grads;
   respect `requires_grad`; do not overwrite grads that another branch may
   have contributed to.
5. **Test it.** Required coverage:
   - numeric gradcheck on a small non-square shape, or exact agreement with
     an unfused reference composition;
   - repeated-index/aliasing cases if the op gathers or reuses an input;
   - a training-loss smoke test if the op is meant for a model path.
6. **Benchmark it** against the unfused composition at the workload shape.
   Report where the fused version loses as well as where it wins.
7. **Document it** in `docs/api.md`, including shapes, constants such as
   epsilon, and any batch-size gate.

Gradcheck pattern used in the test suite: build the same loss with
perturbed leaf data at `eps=1e-3`, compare central differences
`(loss(+eps)-loss(-eps))/(2*eps)` with analytic grads, and assert a
tolerance appropriate for f32 (usually `0.01` for composite losses,
tighter for exact agreement tests).

## Adding or changing a kernel

- Keep buffers contiguous and row-major unless the PR is explicitly a
  layout change.
- Write inner loops unit-stride where possible so LLVM can vectorize.
- Avoid bounds-check-heavy tiling that blocks vectorization; measure, do
  not assume blocking helps. Plain ikj beat the blocked variant at the
  sizes measured for 0.1.0.
- Compare against the existing kernel at small, medium, and large shapes,
  including non-square shapes if the kernel accepts them.
- State thread count. Parallel results under a CPU quota can be
  meaningless; say if the machine was contended.
- Keep a correct reference path in tests even if production uses a fused
  kernel.

## Benchmark rules

Benchmark claims must include hardware, OS, Blood version, commit, thread
count, shapes, warmup/repetition method, and load conditions. Use
`scripts/bench.sh` for a standard report. Interleave A/B runs when
comparing two implementations on a noisy machine and report medians, not
best runs. Never quote a dispatch/startup win as a compute-kernel win.

## Checkpoint changes

BTNS1 layout is documented in `docs/checkpoint-format.md`. Any incompatible
change needs a version bump, a loader that rejects or migrates the old
version explicitly, round-trip tests, and corruption tests. Loading must
validate before mutating parameters.

## Release checklist

See `docs/releasing.md`.
