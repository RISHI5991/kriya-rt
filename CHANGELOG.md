# Changelog

All notable changes to **Vyom** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-19

### Added
- **Phase 1 — Prefill Throughput & INT8 KV:** High-occupancy `64×64×32` (`<= 16 KB` SRAM) and `64×32` fused Gate+Up Q4 GEMMs, in-register SwiGLU, vectorized `bq8` paged GQA prefill attention, and `--kv-quant int8` (2× KV compression).
- **Phase 2 — Continuous Batching & Speculation:** ORCA iteration-level batching with Depth-2 CPU/GPU pipelining (up to `94.3 tok/s` 4× concurrent decode on Qwen2.5-1.5B, `0` swaps on M1 8 GB), 1-pass zero-VRAM `--prompt-lookup` speculation (`3.20×` on Qwen2.5-3B), `--dflash-draft` DFlash 2 block-diffusion drafting, GPU 2-stage top-p/top-k sampling, and `repetition_penalty`.
- **Phase 3 — Radix Prefix Sharing & Persistent SSD Cache:** Paged Radix KV prefix cache (`21.3×–25.9×` faster exact replay TTFT), opt-in `--persistent-cache` SSD Radix cache (`15.43×` cold-restart speedup on Qwen2.5-3B), fail-closed unified-memory budget planner (`--max-memory`, `--max-context`), Spark X2.5 / OptiQ heterogeneous 4/8-bit kernels, aligned MoE routing, and INT8 GDN Radix snapshotting.
- **Phase 4 — Coding-Agent APIs, Launchers & Live Dashboard:** OpenAI `/v1/responses` (monotonic SSE), Anthropic `/v1/messages` and `/v1/messages/count_tokens`, streaming tool/reasoning parser (`<think>`, `<tool_call>`), pure-Rust JSON Schema constrained decoding, 1-command launchers (`vyom serve`, `vyom claude`, `vyom opencode`, `vyom codex`, `vyom hermes`), live `/v1/telemetry`, and embedded zero-dependency dashboard at `/` (`< 35 KB`).
- **1-Command Apple Silicon Distribution:** Added POSIX `install.sh` with SHA-256 verification, `scripts/build_release_package.sh` (stripped + ad-hoc `codesign`ed single `vyom` binary `< 25 MB`), updated `packaging/homebrew/vyom.rb`, and tag-triggered `.github/workflows/release.yml` on `macos-14`.

### Fixed
- **Clean CLI, Hub & Config Error Handling:** Replaced startup `.expect()` / `.unwrap()` panics on missing local paths, Hugging Face Hub fetch failures, and malformed `config.json` files with actionable `Error: ...` messages and non-zero exits (no panics/backtraces).
- **Human-Readable Served Model Name:** Set `descriptor.model_name` (propagated to `/v1/models`, `/v1/telemetry`, dashboard, and launcher auto-detection) to the user's Hugging Face repo ID or local checkpoint directory basename instead of `HF-Auto-<arch>`.
- **Safari/WebKit SSE Buffering:** Attached `X-Content-Type-Options: nosniff` and `Cache-Control: no-cache, no-transform` to SSE streaming responses across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.
- **Dashboard Polish:** Aligned `max_tokens` ceiling (`4096`, default `512`), added full model-name hover tooltip, and guarded single-chunk decode `tok/s` spikes.

### Changed
- Standardized CLI `--version` output to `vyom 0.4.0` (and synced `vyom-convert` / `vyom-train-draft` to workspace version).
- Deep-cleaned internal planning artifacts and legacy pre-rebrand references across docs, scripts, and community policies; updated repository links to `RISHI5991/vyom-rt`.

## [0.3.0] - 2026-12-01
- MLX parity roadmap completion, INT8 KV cache, GGUF `Q4_K` + auto-quantization, and faster Metal prefill.

## [0.2.0]
- Expanded Metal kernel optimizations, speculative decoding, and server API hardening.

## [0.1.0]
- Initial pure-Rust + MSL 3.1 Apple Silicon inference runtime release.
