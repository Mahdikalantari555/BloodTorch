# Examples

## Deterministic MLP training

Build and run:

```sh
./scripts/test.sh
./bloodtorch example
```

Output:

```text
example,mlp,first_loss=1.748386,last_loss=0.017608,params=387
```

The example is implemented as `run_example` in `src/main.blood` so it is
compiled and smoke-tested with the runtime instead of drifting as an
untested snippet. It trains a persistent GELU MLP
(16×8 → 32 → 3) for 60 Adam steps on seeded synthetic data. The same code
path is covered by the `persistent module trains without param cloning`
test.

The shape of the program is the BloodTorch idiom:

```blood
let m = Module.new()
let xid = m.buffer(xdata, [batch, din], false)
let w1 = m.randn_param([din, hid], 0.3f32, 71)
let b1 = m.param(zeros(hid), [hid])
let w2 = m.randn_param([hid, dout], 0.3f32, 72)
let b2 = m.param(zeros(dout), [dout])
m.finalize()

for step in 0u64..60 {
    m.begin_step()
    let h = m.tape.gelu(m.tape.add_bias(m.tape.matmul(xid, w1), b1))
    let logits = m.tape.add_bias(m.tape.matmul(h, w2), b2)
    let loss = m.tape.cross_entropy(logits, targets.clone())
    m.step_adam(loss, 0.01f32)
}
```

Register params/buffers once, finalize, then repeat
`begin_step → forward → step_adam/step_sgd`. Parameter ids stay stable;
activation buffers are recycled by the arena reset.

## Benchmarks as examples

```sh
./bloodtorch bench-quick
./bloodtorch bench-focused
./bloodtorch bench
```

See `docs/benchmarks.md` for method and `docs/hardware-testing.md` for
publishing a report from your machine.
