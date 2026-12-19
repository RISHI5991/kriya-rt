# Contributing to Vyom

Thank you for your interest in contributing to **Vyom**! 🚀

Vyom is an open-source, ultra-high-throughput native Large Language Model (LLM) inference runtime built exclusively for **Apple Silicon (M1–M4, Pro, Max, Ultra)** in **100% pure Rust** and **Metal Shading Language (MSL 3.1)**.

Our mission is to build the fastest, lightest, zero-dependency inference engine on Apple Silicon. We welcome contributors from around the globe—from systems hackers and Metal kernel engineers to Rust developers and documentation writers.

---

## Table of Contents

1. [Code of Conduct](#code-of-conduct)
2. [Getting Started](#getting-started)
   - [Prerequisites](#prerequisites)
   - [Building from Source](#building-from-source)
   - [Running the Test Suite](#running-the-test-suite)
3. [Architecture Overview](#architecture-overview)
4. [How to Contribute](#how-to-contribute)
   - [Writing Metal Shading Language Kernels](#writing-metal-shading-language-kernels)
   - [Adding New Model Architectures](#adding-new-model-architectures)
   - [Benchmarking & Profiling](#benchmarking--profiling)
5. [Pull Request Process](#pull-request-process)
6. [Coding Guidelines](#coding-guidelines)

---

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md). We are committed to providing a welcoming, inclusive, and harassment-free environment for everyone.

---

## Getting Started

### Prerequisites

* **Hardware:** Any Mac with Apple Silicon (M1, M2, M3, or M4 chip).
* **OS:** macOS 14.0 (Sonoma) or newer.
* **Xcode Command Line Tools:**
  ```bash
  xcode-select --install
  ```
* **Rust Toolchain:** Rust 1.85+ (stable, required for Edition 2024):
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```

### Building from Source

Clone the repository and build the workspace:

```bash
git clone https://github.com/RISHI5991/vyom-rt.git
cd vyom-rt

# Build all workspace crates in debug mode
cargo build

# Build optimized release binary
cargo build --release --locked --target aarch64-apple-darwin -p vyom-server --bin vyom
```

The resulting binary will be located at `target/aarch64-apple-darwin/release/vyom`.

### Running the Test Suite

Run the full workspace unit, kernel parity, and API integration test suite (physical-model checkpoint tests are gated with `#[ignore]` when weights are not downloaded):

| Category | Test Suite | Verification Scope |
| :--- | :--- | :--- |
| **Unit Tests** | `vyom-core` | Model descriptors, Q4 quantization, safetensors/GGUF loaders, JSON Schema constraints, memory profiles |
| **Unit Tests** | `vyom-kv` | BSR paged allocator, causal prefix plans, Radix CoW branching, persistent SSD cache |
| **Unit Tests** | `vyom-scheduler` | Continuous batching, chunked prefill SLA preemption, split-K handshakes |
| **Unit Tests** | `vyom-speculate` | Prompt lookup, DFlash 2, EAGLE Medusa draft trees, recursive verification |
| **Metal GPU Tests** | `real_world_validation` | GEMV, prefill GEMM, paged GQA, SwiGLU, RMSNorm, sub-16 boundaries |
| **Metal GPU Tests** | `test_shader_compile` | Fail-closed checkpoint loading, MSL compiler verification, Q4 binding |
| **API Integration** | `vyom-server/tests` | OpenAI/Anthropic APIs, SSE headers, admission control, launchers, dashboard, Radix/SSD exactness |
| **Physical Weights** | `test_real_qwen` | Physical weights validation (gated with `#[ignore]`) |

```bash
# Run all workspace unit, kernel parity, and API integration tests (enforcing Metal GPU)
VYOM_REQUIRE_METAL=1 cargo test --workspace --locked

# Run physical-model integration tests (requires local model checkpoint)
cargo test --workspace -- --ignored
```

---

## Architecture Overview

Vyom is organized as a clean Rust workspace:

```
vyom-rt/
├── crates/
│   ├── vyom-core/       # Model descriptors, Safetensors/GGUF loaders, Q4 quantization, JSON Schema
│   ├── vyom-kv/         # Paged Radix KV-Cache, BSR schedules, persistent SSD prefix cache
│   ├── vyom-metal/      # Native Metal compute pipelines, JIT compilation, GPU encoders
│   ├── vyom-scheduler/  # ORCA iteration-level batching & request state machines
│   ├── vyom-speculate/  # Prompt lookup, DFlash 2 & EAGLE speculative decoding
│   └── vyom-server/     # Axum HTTP server (OpenAI & Anthropic APIs, dashboard, CLI launchers)
├── kernels/
│   └── metal/           # Handcrafted MSL 3.1 compute shaders (.metal)
├── benchmarks/          # Reproducible M1 (8 GB) benchmark harness and JSON results
├── packaging/           # Homebrew formula (packaging/homebrew/vyom.rb)
└── scripts/             # Release packaging scripts (scripts/build_release_package.sh)
```

---

## How to Contribute

### Writing Metal Shading Language Kernels

All compute shaders are located in `kernels/metal/` and compiled at build time into binary metallib bundles.

When authoring or optimizing MSL kernels:
1. **Leverage SIMDgroup Operations:** Apple Silicon GPUs execute 32 threads per SIMDgroup. Use `simdgroup_matrix`, `simd_shuffle_down`, and `simd_broadcast` to keep operations in registers.
2. **Eliminate DRAM Round-Trips:** Fuse operations wherever possible. For example, our `q4_g64_decode_fused_gate_up_swiglu_sub16` kernel computes Gate and Up projections in the same SIMDgroup and applies SwiGLU non-linear multiplication in registers before writing to memory.
3. **Keep SRAM Utilization High:** Utilize threadgroup shared memory (`threadgroup`) for online softmax and K/V tiling.
4. **Sub-16 Threadgroup Tiling:** Avoid threadgroup sizes that cause register spilling; 128 threads (4 SIMDgroups) is typically optimal for M1/M2/M3 ALU occupancy.

### Adding New Model Architectures

We are actively expanding beyond standard dense Llama/Qwen architectures:
* **Fused Projections (e.g., Spark X):** Models that store combined `q_k_v_proj` rather than separated Q, K, and V tensors need a projection splitter in `crates/vyom-core/src/descriptor.rs` and `crates/vyom-metal/src/encoder.rs`.
* **Multi-Head Latent Attention (MLA) (e.g., DeepSeek V2/V3):** Requires low-rank KV compression and decoupled RoPE handling.
* **Mixture of Experts (MoE) (e.g., Mixtral, Qwen MoE):** Routing and top-k expert selection shaders.

If you plan to add support for a new model, please open an **RFC Issue** first using our [Feature Request Template](.github/ISSUE_TEMPLATE/feature_request.yml) to align on design.

### Benchmarking & Profiling

Reproduce the 4-metric suite using the zero-dependency Python stdlib harness:

```bash
# Run against your local Hugging Face / MLX checkpoint cache
python3 benchmarks/bench_baseline.py --help
```

Reports will be written to `benchmarks/reports/`. Submit the resulting JSON with your PR!

---

## Pull Request Process

1. **Fork the repository** and create a feature branch (`git checkout -b feat/my-optimization`).
2. **Verify tests and formatting:**
   ```bash
   cargo fmt --all --check
   cargo clippy --workspace --all-targets --locked -- -D warnings
   VYOM_REQUIRE_METAL=1 cargo test --workspace --locked
   ```
3. **Commit with clean messages:** Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `docs:`, `chore:`).
4. **Open a Pull Request:** Fill out the [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md).
5. **CI Review:** Our GitHub Actions runner will verify formatting, clippy, workspace tests, and release packaging on macOS Apple Silicon runners.

---

## Coding Guidelines

* **Zero Python Dependencies:** The core runtime must remain 100% pure Rust and Metal. Python is permitted only in `benchmarks/` for reproducible external harnesses.
* **Fail-Closed Validation:** Never degrade silently to fallback weights or dummy zeroes. Validate checkpoint shapes and byte counts strictly before execution.
* **Zero Allocations on the Hot Path:** During autoregressive token generation, no heap allocations (`Vec::new`, `Box`, `String`) are allowed in the inner execution loop. Use pre-allocated Unified Memory buffers.
* **Documentation:** Preserve docstrings and comment on non-trivial mathematical or GPU hardware synchronization choices.

Thank you for helping make Vyom the gold standard for Apple Silicon inference! 🦀⚡
