# Vyom — Native Rust & Metal Inference Engine for Apple Silicon

<div align="center">

[![CI](https://github.com/RISHI5991/vyom-rt/actions/workflows/ci.yml/badge.svg)](https://github.com/RISHI5991/vyom-rt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.4.0-emerald.svg)](https://github.com/RISHI5991/vyom-rt/releases)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1--M4)-black.svg)](#hardware-compatibility)
[![Rust](https://img.shields.io/badge/Rust-1.85%2B%20(Edition%202024)-orange.svg)](https://www.rust-lang.org/)

**Pure Rust + handcrafted MSL 3.1 LLM inference engine engineered for M1–M4 MacBooks (8–24 GB Unified Memory).**  
*Single ~12 MiB static binary. Boots in `< 50 ms`. Zero Python. Zero swaps. OpenAI & Anthropic coding-agent APIs with 1-command launchers and a live embedded dashboard.*

[Quick Start](#-quick-start) • [Coding-Agent Launchers](#-1-command-coding-agent-launchers) • [Benchmarks](#-empirical-benchmarks-apple-m1-8-gb) • [APIs & Flags](#-supported-apis--cli-flags) • [Changelog](CHANGELOG.md)

</div>

---

## ⚡ Why Vyom?

* **Single Static Binary:** Pure Rust (Edition 2024, MSRV 1.85) + handcrafted Metal Shading Language (MSL 3.1). Zero Python runtime, zero PyTorch, zero C++ wrappers, `< 25 MB` binary budget (~12 MiB release), `< 50 ms` cold boot.
* **Built for 8–24 GB Apple Silicon:** Memory-budgeted KV pool sizing (`--max-memory`, `--max-context`), `--kv-quant int8` (2× KV compression), 16 KB page-aligned `mmap()` weight loading, and **0 swaps** even under 4× concurrent serving on a base 8 GB M1 MacBook.
* **Fast Multi-Turn & Agentic Serving:** ORCA continuous batching, Paged Radix KV prefix reuse (21.3×–25.9× faster replay TTFT), optional persistent SSD prefix caching (`--persistent-cache`), 1-pass zero-VRAM prompt-lookup speculation (`--prompt-lookup`), DFlash 2 block-diffusion drafting (`--dflash-draft`), and pure-Rust JSON Schema constrained decoding.
* **Drop-In Coding-Agent Stack:** First-class OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) endpoints with tool calling, reasoning/thinking blocks, 1-command launchers (`vyom claude`, `vyom opencode`, `vyom codex`, `vyom hermes`), live `/v1/telemetry`, and a zero-dependency chat/telemetry dashboard at `/`.

---

## 🚀 Quick Start

### Install or Build

```bash
# 1. One-line Apple Silicon installer (SHA-256 verified, installs to /usr/local/bin or ~/.local/bin)
curl -fsSL https://raw.githubusercontent.com/RISHI5991/vyom-rt/main/install.sh | sh

# 2. Or install via Cargo from GitHub (macOS Apple Silicon, Rust 1.85+)
cargo install --git https://github.com/RISHI5991/vyom-rt.git --locked vyom-server

# 3. Or build from source
git clone https://github.com/RISHI5991/vyom-rt.git
cd vyom-rt
cargo build --release --locked --target aarch64-apple-darwin -p vyom-server --bin vyom
./target/aarch64-apple-darwin/release/vyom --version
```

> A Homebrew formula is also included in [`packaging/homebrew/vyom.rb`](packaging/homebrew/vyom.rb).
> To pin a specific release with the installer, pass `VYOM_VERSION=v0.4.0`.

### Start the Server + Live Dashboard

```bash
# Serve a local MLX / Q4_G64 / GGUF / HF checkpoint (or Hugging Face repo ID)
vyom serve \
  --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --kv-quant int8 \
  --prompt-lookup \
  --persistent-cache
```

* Legacy invocation `vyom --model <path_or_repo> ...` remains 100% backward compatible.
* Open the embedded zero-dependency **live telemetry & streaming chat dashboard** at `http://127.0.0.1:8080/`.

---

## 🤖 1-Command Coding-Agent Launchers

With a Vyom server running, connect your favorite coding agent in one command. Each launcher auto-detects the active model via `GET /v1/models` (2s timeout, zero extra HTTP dependencies), exports the matching environment variables, and spawns the CLI:

```bash
vyom claude      # Exports ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN, ANTHROPIC_API_KEY, ANTHROPIC_MODEL, CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
vyom opencode    # Exports OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL (+ ANTHROPIC_* fallback)
vyom codex       # Exports OPENAI_* (+ passes --model <detected_model> unless already specified)
vyom hermes      # Exports OPENAI_* (+ ANTHROPIC_* fallback)
```

Common launcher flags:

* `--host <addr>` (default `127.0.0.1`) and `--port <port>` (default `8080`)
* `--model <name>` (override model ID and skip `/v1/models` auto-detection)
* `--print-env` / `--dry-run` (print exact `KEY=VALUE` lines and target command without spawning)
* `-- <extra args...>` (forward arbitrary arguments straight to the target CLI)

---

## 📊 Empirical Benchmarks (Apple M1, 8 GB)

All numbers below are measured on a physical **Apple M1 (8 GB Unified Memory, macOS)** at `temperature=0.0` using release builds and recorded verbatim in `benchmarks/`.

### 1. Single-Stream Prefill & Decode (`benchmarks/phase3_m1_8gb.json`)

| Model | KV Format | Prompt (tok) | Prefill (tok/s / TTFT ms) | Decode (tok/s / TPOT ms) | Peak Footprint (GiB) | Swaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-1.5B-Instruct-4bit** | BF16 | 128 | 425.5 / 300.8 | **48.3** / 20.69 | 1.18 | 0 |
| ↳ | BF16 | 1024 | 395.5 / 2589.0 | **47.3** / 21.12 | — | — |
| ↳ | BF16 | 2048 | 336.1 / 6092.8 | **45.3** / 22.09 | — | — |
| **Qwen2.5-3B-Instruct-4bit** | BF16 | 128 | 213.2 / 600.4 | **26.5** / 37.73 | 2.08 | 0 |
| ↳ | BF16 | 1024 | 191.3 / 5351.6 | **26.5** / 37.79 | — | — |
| ↳ | BF16 | 2048 | 159.9 / 12805.2 | **25.6** / 39.03 | — | — |
| **Spark-X2.5-4B-OptiQ-4bit** | INT8 | 128 | 160.8 / 796.0 | **16.1** / 62.14 | 3.34 | 0 |
| ↳ | INT8 | 1024 | 149.7 / 6838.1 | **15.4** / 65.13 | — | — |
| ↳ | INT8 | 2049 | 140.5 / 14581.0 | **14.8** / 67.75 | — | — |

### 2. Progression Across v0.3.0 Baseline → Phase 2 → Phase 3 (`benchmarks/*.json`)

| Model | 4× Conc Decode (v0.3.0 → Phase 2 → Phase 3) | Radix Replay Exact TTFT (1024 tok, cold → exact) | Speedup (same-run) | Swaps |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-1.5B-Instruct-4bit** | 34.5 → 70.3 → **94.3 tok/s** | 2585.2 ms → **121.5 ms** *(+64 tok: 388.8 ms)* | **21.3×** | 0 |
| **Qwen2.5-3B-Instruct-4bit** | 17.4 → 35.9 → **52.7 tok/s** | 5229.5 ms → **222.4 ms** *(+64 tok: 780.7 ms)* | **23.5×** | 0 |
| **Spark-X2.5-4B-OptiQ-4bit (INT8 KV)** | 12.9 → 29.2 → **31.6 tok/s** | 7028.5 ms → **271.3 ms** *(+64 tok: 969.9 ms)* | **25.9×** | 0 |

### 3. Speculative Decoding & Cold-Restart SSD Cache (M1 8 GB Spot-Checks)\*

| Feature | Model | Result | Speedup | Parity / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **1-Pass Zero-VRAM `--prompt-lookup`** | `Qwen2.5-3B-Instruct-4bit` | **86.4 tok/s** | **3.20×** | `--temp 0 --max-tokens 220`, 100% greedy parity |
| **1-Pass Zero-VRAM `--prompt-lookup`** | `Spark-X2.5-4B-OptiQ-4bit` (INT8 KV) | **30.1 tok/s** | **1.91×** | `--temp 0 --max-tokens 220`, 100% greedy parity |
| **Cold-Restart `--persistent-cache` SSD** | `Qwen2.5-3B-Instruct-4bit` | **348.4 ms** TTFT | **15.43×** | `1024`-tok prompt across process restart, `--temp 0` |

> \* **Provenance:** Tables 1 & 2 reconcile directly with `benchmarks/baseline_v0_3_0_m1_8gb.json`, `benchmarks/phase2_m1_8gb.json`, and `benchmarks/phase3_m1_8gb.json` (same-run cold → exact ratios for Table 2). Table 3 records verified Phase 2/3 M1 (8 GB) spot-check runs with the flags noted.

---

## 🌐 Supported APIs & CLI Flags

### HTTP Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Embedded zero-dependency live telemetry & streaming chat dashboard (`< 35 KB`) |
| `POST /v1/chat/completions` | OpenAI-compatible Chat Completions (SSE streaming, tools, `reasoning_content`, JSON Schema `response_format`) |
| `POST /v1/responses` | OpenAI Responses API (monotonic SSE events + non-streaming + round-trip) |
| `POST /v1/messages` | Anthropic Messages API (named SSE lifecycle, `cache_control`, `tool_use`/`tool_result`, thinking blocks) |
| `POST /v1/messages/count_tokens` | Anthropic token-counting endpoint |
| `GET /v1/telemetry` | Live JSON telemetry (decode `tok/s`, TTFT, Radix/SSD cache hits, speculation stats, unified memory budget) |
| `GET /metrics` | Prometheus text exposition metrics |
| `GET /v1/models` | Active model listing (used by `vyom claude/opencode/codex/hermes` auto-detection) |
| `GET /health` | Readiness health check |

### Key CLI Flags

| Flag | Purpose |
| :--- | :--- |
| `--model <path_or_repo>` | Local checkpoint directory (MLX Q4, Q4_G64, GGUF Q4_K, HF BF16/F16) or Hugging Face repo ID |
| `--kv-quant <bf16\|int8>` | Select KV cache precision (`int8` cuts KV footprint 2×) |
| `--prompt-lookup` | Enable O(1) zero-VRAM prompt-lookup speculative decoding |
| `--dflash-draft <path>` | Enable DFlash 2 block-diffusion speculative decoding |
| `--persistent-cache` | Enable content-addressed SSD Radix prefix cache across restarts |
| `--max-memory <size>` | Cap unified-memory working-set budget (e.g. `6G`, `4096M`); fails closed if `< 64` KV blocks |
| `--max-context <tokens>` | Cap KV context capacity (supports `K` suffix, e.g. `32K`; alias: `--ctx-size`) |
| `--host` / `--port` | Bind address and port (default `127.0.0.1:8080`) |

---

## Hardware Compatibility

| Generation | Unified Memory | Status |
| :--- | :---: | :--- |
| **Apple M1 / M1 Pro / Max / Ultra** | 8 GB – 128 GB | ✅ Primary validation target (CI + real-model M1 8 GB benchmarks) |
| **Apple M2 / M2 Pro / Max / Ultra** | 8 GB – 192 GB | ⚙️ Architecture compatible (identical MSL 3.1 / SIMD path) |
| **Apple M3 / M3 Pro / Max** | 8 GB – 128 GB | ⚙️ Architecture compatible (no M3-only features required) |
| **Apple M4 / M4 Pro / Max** | 16 GB – 128 GB | ⚙️ Architecture compatible (no M4-only features required) |

---

## Supported Architectures

* **Qwen 2.5** (`0.5B`, `1.5B`, `3B`, `7B+`) — GQA, SwiGLU, RoPE, MLX Q4 / GGUF Q4_K / HF auto-quant
* **Spark X2.5 / OptiQ** (`4B`) — Fused projections, heterogeneous 4/8-bit OptiQ, INT8 KV
* **Llama 3 / 3.1 / 3.2** (`1B`, `3B`, `8B+`) — Standard GQA, RoPE
* **Gemma 2** (`2B`, `9B+`) — 4 RMSNorms/layer, dual logit softcapping
* **SmolLM2 / Mistral** — Sliding window GQA
* **MoE / Hybrid GDN** — Aligned MoE routing kernels & INT8 GDN Radix snapshotting

---

## Reproducing Benchmarks

```bash
# Built-in hardware benchmark (no Python dependencies)
./target/aarch64-apple-darwin/release/vyom --model models/qwen2.5-3b-instruct-mlx-q4 --bench-only

# Full Phase 3 benchmark suite (Python harness)
python3 benchmarks/bench_baseline.py --help
```

---

## Community & License

* See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
* Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE).
