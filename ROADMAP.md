# Vyom Engineering Roadmap

This document tracks architectural milestones for **Vyom** (`vyom-rt`). Verified M1 (8 GB) benchmark artifacts live under `benchmarks/`.

---

## Phase 1: Prefill Throughput, INT8 KV & Core Metal Runtime ✅

- [x] **Pure Rust (Edition 2024, MSRV 1.85) + MSL 3.1 runtime** with zero Python or C++ runtime dependencies.
- [x] **High-occupancy fused Metal kernels:**
  - In-register SwiGLU activation (`simd_shuffle_down(acc, 16u)`).
  - High-occupancy `64×64×32` (`<= 16 KB` SRAM) and `64×32` fused Gate+Up batched Q4 GEMMs.
  - Vectorized `bq8` paged GQA prefill attention and direct output residual accumulation.
- [x] **Zero-conversion direct checkpoint loading:** 16 KB page-aligned `mmap()` for MLX Q4 triplets, native `Q4_G64`, GGUF `Q4_K`, and automatic HF BF16/F16 → Q4 conversion.
- [x] **INT8 KV-cache quantization (`--kv-quant int8`):** 2× KV memory compression with fused BF16↔INT8 append and direct INT8 prefill/decode GQA kernels.
- [x] **Turnkey release packaging:** Single `< 25 MB` static binary (`~12 MiB`), `< 50 ms` cold boot, SHA-256 release tarballs, and Homebrew formula (`packaging/homebrew/vyom.rb`).

---

## Phase 2: Concurrency, Speculative Decoding & Throughput ✅

- [x] **ORCA iteration-level continuous batching** with Depth-2 CPU/GPU overlapped execution (4× concurrent decode up to `94.3 tok/s` on 1.5B, `52.7 tok/s` on 3B, `31.6 tok/s` on Spark-4B INT8, 0 swaps).
- [x] **1-pass zero-VRAM prompt-lookup speculation (`--prompt-lookup`):** `86.4 tok/s` (`3.20×`) on Qwen2.5-3B and `30.1 tok/s` (`1.91×`) on Spark-X2.5-4B INT8 with 100% greedy parity.
- [x] **DFlash 2 block-diffusion speculative drafting (`--dflash-draft`)** and optional EAGLE draft-head verification.
- [x] **GPU 2-stage top-p/top-k sampling** and `repetition_penalty`.
- [x] **Phase 2 M1 (8 GB) benchmark verified** (`benchmarks/phase2_m1_8gb.json`).

---

## Phase 3: Radix Prefix Sharing, Memory Budgets & SSD Cache ✅

- [x] **Paged Radix KV prefix cache** (16-token blocks, copy-on-write sharing): **21.3×–25.9×** faster exact replay TTFT (`121.5 ms` on 1.5B, `222.4 ms` on 3B, `271.3 ms` on Spark-4B INT8).
- [x] **Persistent SSD Radix prefix cache (`--persistent-cache`):** Cold-restart 1024-tok replay in `348.4 ms` (`15.43×`) on Qwen2.5-3B.
- [x] **Fail-closed unified-memory budget planner (`--max-memory`, `--max-context`)** tuned for 8–24 GB Apple Silicon Macs.
- [x] **Architectural breadth:** Spark X2.5 / OptiQ fused projections & mixed 4/8-bit kernels, aligned MoE kernels, and INT8 GDN Radix snapshotting.
- [x] **Phase 3 M1 (8 GB) benchmark verified** (`benchmarks/phase3_m1_8gb.json`).

---

## Phase 4: Agent APIs, Constrained Decoding, Launchers & Live UI ✅

- [x] **OpenAI & Anthropic coding-agent APIs:** Upgraded `/v1/chat/completions` (tools, `reasoning_content`, `developer` role), `/v1/responses` (monotonic SSE events), `/v1/messages`, and `/v1/messages/count_tokens`.
- [x] **Streaming tool/reasoning parser** handling split `<think>` tags, `<tool_call>` blocks, and stop-sequence filtering.
- [x] **Pure-Rust JSON Schema constrained decoding** (zero external regex/grammar crates).
- [x] **1-command coding-agent launchers:** `vyom serve`, `vyom claude`, `vyom opencode`, `vyom codex`, `vyom hermes` (pure-`std::net::TcpStream` `/v1/models` probe, zero new Cargo dependencies).
- [x] **Live `/v1/telemetry` endpoint & embedded zero-dependency dashboard at `/`** (`< 35 KB`, dark-mode streaming chat, reasoning `<details>`, memory bar, 1-click launcher copy drawer).

---

## Phase 5: Future Ecosystem & Frontier Architectures 📋

- [ ] **Multi-Head Latent Attention (MLA):** DeepSeek V2 / V3 compressed `c_KV` projections with decoupled RoPE.
- [ ] **Metal 4 / M5 Tensor Ops & MPSGraph Prefill:** Optional high-density matrix backend for `M >= 64` while keeping M1/M2 MSL fallback intact.
- [ ] **Swift Package (`VyomKit`) & C-FFI:** Native iOS/macOS embedding with zero subprocess overhead.
- [ ] **PyO3 Bindings (`pip install vyom-rt`):** Optional drop-in Python wrapper.
- [ ] **Pre-trained Draft Head Zoo & Hardware Power Telemetry:** Distributed EAGLE/DFlash 2 weights and optional GPU Watt/bandwidth CLI telemetry.

---

## How to Get Involved

1. Check [Issues](https://github.com/RISHI5991/vyom-rt/issues) for `good first issue` or `help wanted` items.
2. Open an RFC in [Discussions](https://github.com/RISHI5991/vyom-rt/discussions).
3. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.
