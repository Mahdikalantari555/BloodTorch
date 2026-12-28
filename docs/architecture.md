# Architecture

BloodTorch is intentionally one small Blood package. There is no plugin
system, dispatcher registry, device abstraction, or code generator in
0.1.0. Those layers are exactly the overhead the project is trying to avoid
for tiny CPU workloads.

## Files

| File | Responsibility |
|---|---|
| `src/kernels.blood` | Dense f32 kernels and SIGReg. Pure buffer math; no tape knowledge. |
| `src/tensor.blood` | `Tensor`, `Node`, `Tape`, op forward/backward, SGD, Adam. |
| `src/module.blood` | Persistent parameters/buffers, step lifecycle, BTNS1 checkpoints. |
| `src/main.blood` | CLI, deterministic example, benchmark harness. |
| `src/*_tests.blood` | Gradchecks, agreement tests, training and checkpoint tests. |

## Tape model

A tensor is not an object graph node. It is an integer id into
`Tape.tensors`. Each op:

1. reads input tensor data by id;
2. allocates an output buffer, usually from the tape pool;
3. appends one `Tensor` and one `Node { op, a, b, c, d, aux, auxf }`;
4. returns the new id.

`Tape.backward(loss)` seeds `loss.grad[0] += 1` and walks nodes in reverse
order, accumulating gradients into input tensors. Because ids are assigned
in topological order, no graph traversal, reference counting, or dispatcher
lookup is needed.

Invariants contributors must preserve:

- `tensors.len() == nodes.len()` after every public op.
- A node's inputs have smaller ids than the node, except saved auxiliary
  tensors created immediately before a fused node (still smaller ids).
- Gradient buffers have the same length as their tensor data.
- An op that derives from inputs sets `requires_grad` if any relevant input
  requires grad.
- Backward accumulates (`+=`) rather than overwriting input grads.
- Fused ops must agree with an unfused reference or pass a numeric
  gradcheck before they are documented as supported.

## Persistent Module and arena reset

`Module` registers parameters and buffers first, then `finalize()` freezes
the persistent mark and sizes Adam state. Each step:

```text
begin_step()  truncate tape to mark, recycle buffers, zero param grads
forward       append graph nodes above the mark
step_adam()   backward(loss), then update params in place
step_sgd()    backward(loss), then update params in place
```

Parameter ids and data survive across steps. Activation and gradient
buffers from the truncated graph go into a small size-keyed pool (a `Vec`
with linear scan; distinct sizes are few, and a hash map measured slower
for tiny graphs). The pool keeps one buffer per size in 0.1.0, so workloads
with many distinct activation sizes can still allocate.

## Kernels

Kernels are plain Blood loops over contiguous row-major `f32` buffers. The
compiler/LLVM owns vectorization. The important shapes are:

- `matmul_fast_assign`: 6-row × 2-k register block — six C rows share
  each pair of B rows, twelve independent FMA chains per inner iteration;
  1.5–1.8× plain ikj at 64²–1024² on the reference VM. `matmul_ikj` remains
  as the readable reference/baseline;
- `matmul_atb_fast_assign` / `matmul_abt_fast_assign`: transpose-free
  backward forms with the same register blocking; no transposed copies in
  matmul or minGRU backward;
- `matvec_fast_assign`: four rows share each x element (~1.35× the older
  acc4 kernel); `matvec_transpose_accum` is the unit-stride backward form;
- fused minGRU: one tape node, saved gate/projection tensors, batch-1
  outer-product backward;
- fused RMSNorm+matvec: no materialized normed intermediate;
- fused SIGReg: rotation recurrence instead of trig per quadrature node,
  with a reusable workspace.

Known kernel truth: register blocking is not yet a packed oneDNN-class
GEMM. N-column blocking was tried and lost badly (~4 GFLOPS) because the
variable inner bounds block LLVM vectorization — the same failure as the
old tile-blocked kernel. A kernel PR must show the shapes where it wins
and loses; do not replace a general path with a specialization that only
wins one benchmark size.

## Capabilities and safety surface

`src/package.blood` declares caps `[.Env, .Stdio, .Scheduler]`. The runtime
does not need network or filesystem access. Checkpoint APIs operate on byte
buffers; the caller owns file IO. Keep it that way unless a feature truly
needs a new capability and the PR explains the expanded surface.

The API is programmer-trusted in 0.1.0: ids, shapes, indices, and target
classes are not comprehensively validated. Invalid use can trap. Hardening
this without adding dispatch-level overhead to every op is an open design
problem; see the roadmap.

## Non-goals for 0.1.0

- Transformer/attention-first design.
- GPU or distributed execution.
- General broadcasting, views, sparse tensors, or many dtypes.
- PyTorch checkpoint/API compatibility.
- A plugin/op registry.

A proposal to add one of these needs a workload, measurements, and a reason
the current small design cannot serve it.
