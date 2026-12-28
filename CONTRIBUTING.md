# Contributing to BloodTorch

Thanks for helping test a very small runtime on real hardware. Bug reports,
hardware reports, documentation fixes, kernels, and ops are all useful —
especially reports that say exactly what machine and toolchain produced a
result.

## Before you start

- BloodTorch is pre-alpha and pins **Blood 0.0.25** in `workspace.blood`.
  Please do not upgrade the toolchain inside an unrelated change.
- BloodTorch is licensed under **MIT + NO CLAUDE (MITNC-1.0)**; see
  `LICENSE`. By contributing, you agree your contribution is licensed
  under the same terms, including the Section 2 exclusion flow-down.
- Keep the runtime Blood-native. Do not add a Python dependency to build,
  test, train, infer, or benchmark BloodTorch itself. External comparison
  harnesses belong in an issue or a clearly separated appendix, not in the
  runtime tree.

## Development setup

Install Blood 0.0.25 as shown in the README, then run:

```sh
./scripts/test.sh
./bloodtorch example
./bloodtorch bench-quick
```

`scripts/test.sh` runs `blood check`, `blood test --release`, a release
build, and CLI smoke tests. It fails if the Blood version is not 0.0.25
unless `BLOODTORCH_ALLOW_TOOLCHAIN_MISMATCH=1` is set for an explicit
toolchain-upgrade experiment.

## The change discipline

BloodTorch follows a deliberately small-change discipline:

1. Read the code your change touches before editing it.
2. Ask whether the change is needed at all.
3. Reuse an existing op/kernel/helper before writing a new one.
4. Prefer Blood stdlib/platform facilities before adding a dependency.
5. Prefer deletion over addition.
6. Write the smallest complete change — no speculative abstraction,
   configuration, or compatibility layer nobody asked for.
7. Never cut validation, error handling, security checks, or tests for
   non-trivial logic to shrink a diff.

Clean, high-quality code beats a clever one-liner. If a shortcut creates a
known correctness or safety hole, say so in the PR instead of hiding it.

## Pull requests

A good PR states:

- the problem and the smallest change that solves it;
- files touched and any public API or checkpoint-format impact;
- exact commands run, with pass/fail results;
- benchmark before/after numbers for kernel or tape changes, including
  hardware, Blood version, thread count, shapes, warmup/repetitions, and
  whether the machine was otherwise loaded;
- negative results. A fused op that loses at some batch size is useful
  knowledge; document the gate instead of deleting the evidence.

For a new op, follow the checklist in `docs/development.md`. At minimum it
needs forward code, backward code, a numeric gradcheck or an
unfused-reference agreement test, edge-shape coverage, and API docs.

## Issues

Use the templates:

- **Bug report** for incorrect results, crashes, build failures, or docs
  that contradict behavior.
- **Hardware report** for a standard `scripts/bench.sh` report from a new
  CPU/OS/toolchain combination.
- **Feature request** for an op, kernel, or workflow. Include the workload
  shape and why existing ops cannot express it efficiently.

Please remove private hostnames, usernames, paths, and unrelated environment
details from logs before posting.

## Conduct

Participation is governed by `CODE_OF_CONDUCT.md`. Be direct about technical
disagreement and generous about people learning a pre-alpha language.
