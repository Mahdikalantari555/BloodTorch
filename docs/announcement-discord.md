# Discord announcement (ready to post)

Copy-paste text for the Blood Discord. Replace the repo link if the
repository lands under a different owner/name.

---

🩸🔥 **BloodTorch 0.1.0 — a tiny CPU tensor runtime with autograd, written entirely in Blood**

I built BloodTorch for the regime where Python framework overhead *is* the
problem: tiny models, batch-1 online updates, recurrent/JEPA workloads,
agent decode steps, and shipping one small native binary.

**What's in it**
• f32 contiguous tensors + arena-tape reverse-mode autograd (no dispatcher, no refcounting, no interpreter)
• 25 tape ops incl. 2D broadcasting, fused minGRU and RMSNorm+matvec, causal attention as a composition, SIGReg kernel, SGD + Adam/AdamW + grad clipping
• Persistent `Module`: params/optimizer state survive steps, activation buffers recycle through an arena pool
• BTNS1 checkpoints (CRC-validated, validate-before-mutate)
• Capability-scoped: `[.Env, .Stdio, .Scheduler]` — no network, no filesystem
• ~1,800 lines of runtime, 629 KB binary, 14/14 tests incl. numeric gradchecks
• Tiny transformer LM trains end-to-end: 92k params, loss 4.65 -> 0.0004 in 200 steps (~0.6 s)
• Zero Python anywhere in build/test/train/bench

**Honest numbers** (shared 4-vCPU EPYC VM, Blood 0.0.25, single thread)
• Tiny graph build+backward: **0.52 µs** (~100× lower dispatch than PyTorch eager)
• Startup **~1 ms**, RSS **~11 MB** (vs ~3–5 s `import torch`, ~220 MB)
• Register-blocked kernels: matmul **~45 GFLOPS** at 512² single-thread (129 GFLOPS par4), matvec **~4.2 GMAC/s**, transformer step **3.1 ms**
• And the other half: PyTorch/oneDNN still wins raw compute kernels. We're closing that gap in the open, not pretending it's closed.

**Where I need contributors**
1. 🖥️ **Hardware reports** — run `./scripts/bench.sh quick` on ARM Linux, Apple Silicon, older x86, many-core boxes and post the report. One command, standard format.
2. ⚡ **Packed GEMM/matvec microkernels** on top of the register block (B-panel packing is the next lever; N-blocking already measured and rejected — bounds checks kill vectorization).
3. 🧵 **Parallel backward** above a measured size threshold.
4. 🧪 Ops you actually need, with gradchecks — the adding-an-op guide is in `docs/development.md`.

Repo: https://github.com/Mahdikalantari555/BloodTorch
License: MIT + NO CLAUDE (MITNC-1.0) — MIT-style rights for everyone except the Excluded Parties in the license; source-available, read it before reuse.

Small runtime, small diffs, measured claims. Come break it on your hardware. 🩸
