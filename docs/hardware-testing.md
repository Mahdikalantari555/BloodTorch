# Hardware Testing

BloodTorch needs results from hardware the maintainers do not own: older
x86-64 CPUs, ARM Linux, Apple Silicon, low-memory machines, and machines
with many cores. A careful negative result is as valuable as a fast one.

## Quick report

Install Blood 0.0.25 (README), clone the repo, then run:

```sh
./scripts/bench.sh quick
```

This builds the release binary, runs the deterministic example, collects
system information, runs `bench-quick`, and writes
`benchmark-report.md`. For the full suite:

```sh
./scripts/bench.sh full
```

To choose the output path:

```sh
./scripts/bench.sh quick reports/my-machine.md
```

Review the report before posting. Remove private hostnames, usernames, or
paths if your environment leaks them into compiler or OS strings. Then open
a **Hardware report** issue and paste or attach the report.

## What the report contains

- date (UTC), BloodTorch commit and dirty/clean state when git is present;
- Blood and Clang versions;
- OS/kernel and architecture;
- CPU model and logical core count;
- total RAM when the OS exposes it;
- binary size;
- deterministic example output;
- benchmark CSV lines: `bench,<name>,<median_ms>,<throughput/note>`.

The script does not send anything anywhere. It only writes a local file.

## How to get a trustworthy run

1. Plug in laptops and note the power mode. Battery saver can halve CPU
   frequency.
2. Close heavy background work if you can. If you cannot, say so in the
   report; a contended result is still useful if labeled.
3. Run `quick` twice. If the two reports differ by more than ~20% on the
   same line, run a third time and post all of them or explain the noise.
4. Note virtualization and CPU quotas. A VM with 4 visible vCPUs and a
   1.5-CPU quota behaves nothing like 4 physical cores, especially for the
   parallel matmul lines.
5. Note compiler target flags if you set any (for example `BLOOD_CPU`).
   Default builds are the comparable baseline.

## Interpreting lines

- `dispatch_tiny_graph`: per-graph overhead. This is BloodTorch's home
  turf; expect sub-microsecond to a few microseconds.
- `matmul_*_ikj`, `matvec_*`: raw kernel throughput. Compare with the
  reference report, but expect oneDNN/PyTorch to win until packed
  microkernels land.
- `matmul_*_par4`: fixed 4-way row split. On machines with fewer cores or
  a CPU quota this can be slower than single-thread; that is a result, not
  a failure.
- `online_module_fused_d192`: batch-1 fused minGRU update, the
  conversation-time learning shape.
- `example,mlp,...`: correctness smoke. The loss values should match the
  README for the pinned toolchain; a mismatch is a bug report, not a
  benchmark.

## Reporting a failure

If build, test, or example fails on your hardware, open a **Bug report**
instead and include the same system information plus the exact failing
command and output. Unsupported platform results are also worth reporting:
Blood 0.0.25 supports macOS arm64, Linux x86-64, and Linux arm64; Windows
support in Blood is experimental and BloodTorch does not claim it yet.
