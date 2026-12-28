# API Reference

BloodTorch 0.1.0 is a Blood package in namespace `bloodtorch`. The public
surface is intentionally close to the implementation: ids, buffers, and
shapes are visible. There is no stable-API guarantee before 1.0.

## Conventions

- Tensors are f32, contiguous, and row-major.
- A tensor handle is a `u64` id into a `Tape`.
- Shapes are `Vec<u64>`; most ops expect rank-2 `[rows, cols]` tensors.
- Invalid ids, shapes, indices, or target classes may trap. Validate at
  your application boundary.
- Backward accumulates gradients. Zero them explicitly or use
  `Module.begin_step()`.

## Tape

```blood
let t = Tape.new()
let x = t.tensor([1.0f32, 2.0f32], [1u64, 2u64], true)
let y = t.sum(t.mul(x, x))
t.backward(y)
```

Core constructors:

| API | Meaning |
|---|---|
| `Tape.new()` | Empty tape. |
| `Tape.tensor(data, shape, requires_grad)` | Leaf tensor; data is moved in. |
| `Tape.zeros(shape, requires_grad)` | Zero leaf. |
| `Tape.randn(shape, scale, seed)` | Normal random leaf with `requires_grad=true`. |
| `Tape.set_data(id, data)` | Overwrite a persistent tensor's data in place. |
| `Tape.zero_grad(ids)` | Zero grads for the listed ids. |
| `Tape.backward(loss)` | Reverse-mode backward from a scalar loss id. |
| `Tape.mark()` / `Tape.reset(mark)` | Arena checkpoint/truncate; used by `Module`. |

Direct access is available through `t.tensors[id].data`,
`t.tensors[id].shape`, and `t.tensors[id].grad`.

## Ops

All ops return a new tensor id and append one tape node, except fused
minGRU which also appends two saved leaf tensors before its node.

| Op | Input shapes | Output | Notes |
|---|---|---|---|
| `matmul(a, b)` | `[m,k] @ [k,n]` | `[m,n]` | ikj kernel |
| `matvec(w, x)` | `[rows,cols] @ [cols]` | `[rows]` | acc4 kernel |
| `add/sub/mul/div(a, b)` | 2D broadcastable | broadcast shape | dims must match or be 1; backward reduces |
| `add_bias(a, bias)` | `[rows,d]`, `[d]` | `[rows,d]` | row-bias broadcast |
| `exp/log/sqrt/tanh(a)` | any | same | elementwise |
| `mean(a)`, `mse(a, b)` | any / same shape | `[1]` | compositions |
| `attention(q, k, v, causal)` | `[seq,d]` each | `[seq,d]` | single-head SDPA composition |
| `relu(x)` / `gelu(x)` / `silu(x)` / `sigmoid(x)` | any shape | same | GELU is tanh approximation |
| `scale(x, s)` | any shape | same | scalar multiply |
| `sum(x)` | any shape | `[1]` | scalar loss helper |
| `softmax(x)` | `[rows,d]` | `[rows,d]` | row-wise, max-subtracted |
| `rmsnorm(x, gain)` | `[rows,d]`, `[d]` | `[rows,d]` | ε=1e-6 |
| `layernorm(x, gain)` | `[rows,d]`, `[d]` | `[rows,d]` | gain only, ε=1e-5 |
| `embedding(w, indices)` | `[vocab,d]`, indices | `[len,d]` | repeated indices accumulate grad |
| `cross_entropy(logits, targets)` | `[rows,classes]`, targets | `[1]` | mean loss |
| `transpose(x)` | `[rows,cols]` | `[cols,rows]` | copies |
| `mingru(x, h, wz, wh)` | `[batch,din]`, `[batch,d]`, `[din,d]`, `[din,d]` | `[batch,d]` | fused; best at batch 1 |
| `rmsnorm_matvec(w, x, gain)` | `[rows,d]`, `[d]`, `[d]` | `[rows]` | fused decode step |

Fused minGRU computes:

```text
z  = sigmoid(x @ Wz)
h' = h + z * (x @ Wh - h)
```

At batch 16 on the reference VM, fused minGRU measured slower than the
unfused tape composition; at batch 1 it is the online-update path. Choose
by measurement on your hardware and batch size.

## Module

```blood
let m = Module.new()
let xid = m.buffer(xdata, [batch, din], false)
let w1 = m.randn_param([din, hid], 0.3f32, 71)
let b1 = m.param(zeros(hid), [hid])
m.finalize()

m.begin_step()
let loss = /* build graph on m.tape */
m.step_adam(loss, 0.01f32)
```

| API | Meaning |
|---|---|
| `Module.new()` | Empty persistent module. |
| `Module.param(data, shape)` | Register a parameter before `finalize()`. |
| `Module.randn_param(shape, scale, seed)` | Register a random parameter. |
| `Module.buffer(data, shape, requires_grad)` | Register a persistent input/state buffer. |
| `Module.finalize()` | Freeze persistent mark; size Adam state. |
| `Module.set_buffer(id, data)` | Overwrite a buffer before a step. |
| `Module.begin_step()` | Reset arena to mark; zero parameter grads. |
| `Module.step_adam(loss, lr)` | Backward + Adam update. |
| `Module.step_adamw(loss, lr, wd, max_norm)` | Backward + clip + AdamW; returns pre-clip norm. |
| `Module.step_sgd(loss, lr)` | Backward + SGD update. |
| `Module.param_count()` | Total parameter elements. |
| `Module.checkpoint_bytes(names)` | Serialize params to BTNS1 bytes. |
| `Module.load_checkpoint(bytes)` | Validate and load BTNS1; returns `bool`. |

Register all params/buffers before `finalize()`. Do not register new
persistent tensors after training has started in 0.1.0.

## Optimizers

- `sgd_step(tape, ids, lr)`: plain SGD, no momentum or weight decay.
- `Adam.new(total_params)` and `Adam.update(tape, ids, lr)`: flat m/v
  state over the concatenation of `ids` in the same order every call.
  β₁=0.9, β₂=0.999, ε=1e-8 are fixed in 0.1.0.

## SIGReg kernel API

`sigreg_ref(z, proj, batch, k, dirs, dz)` is the reference implementation.
`SigregWs.new(batch, k, dirs, proj)` plus
`sigreg_fused(z, proj, ws, dz)` is the reusable-workspace fused path. Both
return the loss and overwrite `dz` with dLoss/dz. These are kernel APIs,
not tape ops; integrating SIGReg gradient into a tape graph is application
code in 0.1.0.

## CLI

```text
bloodtorch hello
bloodtorch example
bloodtorch bench-quick
bloodtorch bench-focused
bloodtorch bench
bloodtorch version
bloodtorch help
```

Legacy aliases `bench5` (= `bench-quick`) and `bench2`
(= `bench-focused`) are retained for reproducing historical reports.
