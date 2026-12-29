# Vision: replacing PyTorch, layer by layer

BloodTorch's ambition is explicit: **become a complete replacement for
PyTorch** for training and inference, in a single capability-scoped Blood
binary with no Python interpreter, no dispatcher, and no multi-hundred-MB
install. That is a multi-year scope. This document defines what "complete"
means, what exists today, and the order we intend to build it — so
contributors can pick a layer and know exactly what done looks like.

We will not claim replacement before it is measured. Every layer below
ships with gradchecks, benchmarks against the incumbent on the same
machine, and honest negative results.

## What "complete replacement" means

A user can delete PyTorch from a project when all of these hold:

1. **Tensor core** — N-d tensors, broadcasting, views/strides, indexing,
   dtypes (f32/f16/bf16/int8/int64/bool), devices, deterministic seeds.
2. **Autograd** — reverse mode over the full op catalog, higher-order
   gradients where they matter, gradient checkpointing, mixed precision.
3. **NN library** — linear/conv/recurrent/attention/norm/embedding/dropout
   modules, losses, initializers, fused kernels for hot paths.
4. **Optimizers & schedules** — SGD/momentum, Adam/AdamW, Muon-class
   matrix optimizers, LR schedules, grad clipping, EMA.
5. **Data** — datasets, samplers, tokenizers (BPE), Arrow/columnar input,
   streaming and indexed corpora, augmentation.
6. **Checkpoint interop** — SafeTensors and GGUF load/save, Hugging Face
   config/tokenizer compatibility for decoder models, resumable training
   state (optimizer, RNG, data cursor).
7. **Inference** — KV cache (paged, quantized), continuous batching,
   speculative decoding, sampling, a serving endpoint.
8. **Quantization & adapters** — INT8/INT4/NF4 packed weights, LoRA/QLoRA
   training, activation storage in f16/bf16.
9. **Compilation** — graph capture, kernel fusion, static-shape plans with
   buffer reuse, ahead-of-time export to a single binary.
10. **Parallelism** — multi-thread CPU, GPU backends (Metal, WebGPU/Vulkan,
    CUDA-class), data/pipeline/tensor/expert parallelism, collectives.
11. **Ecosystem** — profiler, memory planner, model zoo recipes
    (decoder, MoE, state-space, vision), packaging for every desktop OS.

## Where BloodTorch stands (0.1.0 MVP)

| Layer | Today | Gap |
|---|---|---|
| Tensor core | f32 contiguous 1D/2D, 2D broadcasting, transpose copy | N-d, views, dtypes, indexing |
| Autograd | arena tape, 25 ops, fused minGRU/RMSNorm-matvec | catalog breadth, checkpointing, AMP |
| NN | embedding, norms, attention (composition), MLP/transformer examples | module library, conv, dropout |
| Optimizers | SGD, Adam, AdamW, grad clipping | schedules, Muon, EMA |
| Data | caller-owned buffers | datasets, BPE, Arrow |
| Checkpoints | BTNS1 + CRC, validate-before-mutate | SafeTensors/GGUF/HF interop |
| Inference | matvec decode step, online update | KV cache, batching, serving |
| Quantization | none | packed INT4/INT8/NF4, LoRA |
| Compilation | fused kernels, arena buffer reuse | graph capture, fusion pass |
| Parallelism | parallel matmul chunks | parallel backward, GPU, distributed |
| Ecosystem | hardware reports, CI, docs | profiler, recipes, packaging |

The wedge is real and measured (2026-12-29 interleaved head-to-head,
`docs/benchmark-results/2026-12-29-amd-epyc-9d25.md`): 0.86 µs graph
dispatch (~51× below PyTorch eager), ~1.2 ms startup, 12.5 MB RSS,
643 KB binary, 28.5 GFLOPS single-thread matmul at 512² and
2.7 GMAC/s matvec on the reference VM. PyTorch still wins raw compute
kernels by 1.4–3.8× and, obviously, breadth. The plan below closes
breadth without giving up the wedge.

## Phases

### 0.2 — Tensor completeness
N-d shapes with checked broadcasting, strided views (transpose/reshape/
slice without copies), indexing/gather/scatter, reduction ops over axes,
conv2d, dropout, and the elementwise catalog (pow, rsqrt, clamp, erf).
Exit: a CNN and a transformer train end-to-end; every op gradchecked.

### 0.3 — Training system
Module library (Linear, Embedding, norms, attention blocks, MoE router),
LR schedules, Muon, activation checkpointing, mixed precision with
f16/bf16 activation storage, BPE tokenizer, indexed/streaming datasets,
resumable checkpoints with optimizer + data cursor.
Exit: 10M-parameter decoder recipe trains and resumes bit-exactly.

### 0.4 — Interop and inference
SafeTensors + GGUF load/save, HF decoder config/tokenizer loading,
paged KV cache, continuous batching, speculative decoding, sampling,
INT8/INT4/NF4 packed inference, LoRA/QLoRA fine-tuning, serving endpoint.
Exit: a public small decoder loads, generates, and fine-tunes offline.

### 0.5 — Compilation and GPU
Graph capture with fusion (norm+matvec, SwiGLU, attention), static plans
with buffer reuse, Metal and WebGPU/Vulkan backends behind the same tape,
device-resident training.
Exit: decoder training step on GPU beats CPU tape by a measured margin,
with identical gradients.

### 0.6 — Parallel training
Data, pipeline, tensor, and expert parallelism over local streams first,
then multi-process collectives; sharded optimizer state; restart with a
different layout.
Exit: combined DP+PP+TP run resumes under a changed topology.

### 1.0 — Replacement claim
The checklist at the top, verified: parity tests against PyTorch for the
op catalog, published benchmarks on multiple hardware classes, packaging
for Linux/macOS/Windows, and a migration guide. Only then do we say
"replacement" without qualifiers.

## Principles that do not change

- **Blood-native.** No Python dependency in build, train, inference, or
  test. Interop formats yes; interpreter no.
- **Capability-scoped.** The runtime asks for Env/Stdio/Scheduler only;
  file and network access stay with the caller or explicit layers.
- **Measured claims.** Every kernel and layer ships with numbers,
  including where it loses. Deletion beats addition; the smallest
  complete change wins.
- **Small binary.** Footprint is a feature. A layer that needs a 200 MB
  dependency does not merge.
