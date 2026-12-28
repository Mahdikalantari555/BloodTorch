# BTNS1 Checkpoint Format

BloodTorch checkpoints are byte buffers produced by
`Module.checkpoint_bytes(names)` and consumed by
`Module.load_checkpoint(bytes)`. The caller owns file IO, so the runtime
needs no filesystem capability.

The magic remains `BTNS` from the bloodtensor prototype so existing
checkpoints stay loadable after the BloodTorch rename.

## Layout

All integers are little-endian. Floats are raw IEEE-754 f32 bits stored as
little-endian u32 values.

```text
offset  size  field
0       4     magic "BTNS"
4       1     version = 1
5       4     u32 tensor_count
then, per tensor, in parameter registration order:
        2     u16 name_len
        N     name bytes (UTF-8, no terminator)
        1     u8 ndim
        4*ndim u32 dims
        8     u64 numel
        4*numel f32 payload
last    4     u32 CRC-32 (IEEE) over all preceding bytes
```

## Loading rules

`load_checkpoint` returns `false` without mutating any parameter when:

- the buffer is truncated;
- magic or version does not match;
- CRC-32 does not match;
- tensor count differs from the module's parameter count;
- any tensor rank, shape, or numel differs from the registered parameter;
- payload bounds exceed the buffer or trailing bytes remain.

Validation completes before any parameter is overwritten.

## Known limitations

- Tensors are matched by registration order. Names are stored and
  count-checked, but 0.1.0 does not verify that each stored name equals the
  expected name. Register parameters in the same order with the same names.
- Only parameters are stored. Optimizer state, buffers, RNG state, and
  training step are not checkpointed.
- CRC-32 detects accidental corruption. It is not a signature; do not load
  checkpoints from untrusted sources into a privileged process without your
  own authentication.

## Compatibility policy

An incompatible layout change must bump the version byte, keep rejecting
unsupported versions, and ship round-trip plus corruption tests. A future
version should also verify names and consider optimizer-state storage.
