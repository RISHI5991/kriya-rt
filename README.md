# KriyaRT — Ultra-Lightweight Native Metal Inference Engine for Apple Silicon

<div align="center">

[![CI](https://github.com/RISHI5991/kriya-rt/actions/workflows/ci.yml/badge.svg)](https://github.com/RISHI5991/kriya-rt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.3.0-emerald.svg)](https://github.com/RISHI5991/kriya-rt/releases)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1--M4)-black.svg)](#hardware-requirements)
[![Rust](https://img.shields.io/badge/Rust-1.85%2B%20(Edition%202024)-orange.svg)](https://www.rust-lang.org/)
[![Homebrew](https://img.shields.io/badge/Homebrew-RISHI5991%2Ftap%2Fkriya-yellow.svg)](packaging/homebrew/kriya.rb)

**Native Rust and Metal inference runtime for Apple Silicon.**  
*Engineered for zero-dependency local model execution, memory-aware serving, and low-latency decode without Python or PyTorch overhead. Boots in 30ms. Single ~20MB static binary.*

[Key Innovations](#-key-architectural-innovations) • [Empirical Benchmarks](#-empirical-hardware-benchmarks-apple-silicon-m1-8gb) • [Quick Start](#-quick-start-in-60-seconds) • [OpenAI API Usage](#-openai-compatible-local-serving) • [Roadmap](ROADMAP.md) • [Contributing](CONTRIBUTING.md)

</div>

---

## ✨ What's New in v0.3.0

* **40–50% Faster Prompt Prefill:** High-occupancy `64×64×32` (`8.96 KB` SRAM, 3 threadgroups/core) and `32×64` batched Q4 Metal GEMMs (`m64_n64`, `m32_n64`), coalesced aligned split-QKV projections (`qkv_gemm_m64_n64`/`m32_n64`), `bsr_paged_gqa_prefill_stage1_bq8` dispatch across `8..=512` tokens (`1.85×–1.96×` faster than 4-warp MMA), and single-command-buffer prefill up to `512` tokens.
* **INT8 KV Cache Quantization (`--kv-quant int8`):** Cuts KV-cache footprint in half via fused BF16↔INT8 append (`fused_qknorm_rope_and_kv_append_int8`) and direct INT8 prefill/decode GQA kernels.
* **GGUF `Q4_K` + Automatic HF Quantization:** Added `GgufArchive::to_model_arch_descriptor()`, `q4_k_decode_gemv` Metal kernel (`BlockQ4K`), and automatic Hugging Face BF16/F16→Q4 checkpoint conversion at startup (`auto_convert_hf_dir_to_q4`).
* **Pipelined Runtime & OpenAI API Features:** Depth-2 CPU/GPU overlapped execution (`submit_forward_and_sample_batch` / `collect_forward_and_sample_batch`), GPU parallel 2-stage top-p/top-k sampling (`gpu_token_sampler_stage1`/`stage2`), `repetition_penalty`, `response_format: {"type": "json_object"}` constrained decoding, and `--draft-model` / `--prompt-lookup` speculative verification.
* **Hardening & Correctness Fixes:** Extracted standalone `MetalPipelineCache` + `PipelineConstantsConfig`, fixed temporary-buffer zero-copy UAF in weight binding, switched prefill CSR page layout to `build_parallel_prefill_layout`, and fixed the `threadgroup_barrier` ordering bug after `simdgroup_store` in `bsr_paged_gqa_tiled_mma_prefill_4warp` (`159` workspace tests passing).

---

## ⚡ Why KriyaRT?

Apple's **MLX** is an extraordinary general research and array computing framework, but production edge inference on Mac hardware shouldn't require a Python interpreter, heavy virtual environments, PyTorch/NumPy dependencies, and 2-second startup times.

**KriyaRT** is built from first principles for one mission: **delivering maximum memory-bandwidth decode throughput and minimal resident memory footprint on physical Apple Silicon Macs.**

```
=============================================================================================
                          DECODE THROUGHPUT (Tokens / Second)
=============================================================================================
Model: Qwen 2.5 1.5B / 3B Instruct (4-bit Group-64) on Apple M1 (8 GB Unified Memory)

Qwen2.5-1.5B  | Apple MLX (0.29.3) [===========================] 48.8–49.5 tok/s
Qwen2.5-1.5B  | KriyaRT v0.3.0     [=============================] 51.2–51.3 tok/s (+5%)
Qwen2.5-3B    | Apple MLX (0.29.3) [======================]      26.7–28.1 tok/s
Qwen2.5-3B    | KriyaRT v0.3.0     [=======================]     27.3–28.8 tok/s (Parity+)
=============================================================================================
```

* **⚡ Competitive Decode & Upgraded Prefill:** Beats or matches Apple MLX decode throughput via register-level fused SwiGLU, `sub8_4row` GEMV, and Depth-2 pipelining, while `v0.3.0` narrows prefill latency by **40–50%** using high-occupancy `64×64×32` Metal kernels and `bq8` GQA prefill.
* **📦 Single Standalone Binary:** Static executable in pure Rust + MSL. 0 Python. 0 CUDA. 0 external C++ libraries.
* **🔄 Direct Checkpoint Ingestion:** Accepts MLX affine triplets (`.weight` + `.scales` + `.biases`), native `Q4_G64`, GGUF (`Q4_K` / `Q8_0` / `Q4_0`), and uncompressed Hugging Face BF16/F16 directories (converted automatically on load).
* **🧠 Minimal Memory Footprint:** Operates comfortably on 8 GB base Apple Silicon Macs, with `--kv-quant int8` providing 2× KV-cache compression for longer contexts.
* **🌐 Production-Ready Serving:** Built-in ORCA iteration-level selective batching, Paged Radix KV caches with copy-on-write prefix sharing, and an OpenAI-compatible `/v1/chat/completions` HTTP server with SSE streaming, `repetition_penalty`, and `json_object` mode.

---

## 🏗️ Architecture Pipeline

```mermaid
flowchart LR
    subgraph Storage ["Hugging Face / MLX Hub Checkpoint"]
        W[".weight (Q4_G64)"]
        S[".scales (BF16)"]
        B[".biases (BF16)"]
    end

    subgraph Host ["Zero-Copy Unified Memory Manager"]
        MMAP["Direct mmap() Loader"]
        RADIX["Paged Radix KV Cache (16-tok blocks)"]
        ORCA["ORCA Iteration-Level Scheduler"]
    end

    subgraph GPU ["Apple Silicon Metal GPU (MSL 3.1)"]
        ROPE["Fused RoPE + KV Cache Write"]
        ATTN["Vectorized BQ8 Prefill / BSR Paged GQA"]
        SWIGLU["Fused Gate+Up SwiGLU in Registers"]
        OUT["Direct Residual Accumulation (y += x @ W^T)"]
    end

    subgraph Output ["Client Serving Layer"]
        CLI["Interactive Streaming CLI"]
        API["OpenAI /v1/chat/completions (SSE)"]
    end

    W --> MMAP
    S --> MMAP
    B --> MMAP
    MMAP --> RADIX
    ORCA --> GPU
    RADIX --> ATTN
    ROPE --> ATTN --> SWIGLU --> OUT --> Output
```

---

## ⚡ Empirical Hardware Benchmarks (Apple Silicon M1, 8GB)

Post-optimization `--bench-only` (`--release`) measurements on a physical **Apple Silicon M1 (8 GB Unified LPDDR4X Memory, macOS)** at temperature 0.0, compared against our recorded M1 baseline for **Apple MLX (0.29.3)**:

### 1. Autoregressive Decode Throughput (Time Per Output Token — TPOT)

| Model | Context Length | Apple MLX (0.29.3 Ref) | KriyaRT v0.3.0 (Live M1) | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen 2.5 3B Instruct** *(MLX Q4)* | 69 tokens *(vs 64 MLX)* | 27.5 tok/s (36.4 ms) | **27.3–28.3 tok/s** (35.3–36.6 ms) | **Parity / +2.9%** |
| **Qwen 2.5 3B Instruct** *(MLX Q4)* | 208 tokens *(vs 255 MLX)* | 28.1 tok/s (35.6 ms) | **25.0–28.8 tok/s** (34.7–40.0 ms) | **Parity** |
| **Qwen 2.5 3B Instruct** *(MLX Q4)* | 313 tokens *(vs 512 MLX)* | 26.7 tok/s (37.5 ms) | **27.9–28.6 tok/s** (35.0–35.8 ms) | **+4.5–7.1% faster** |
| **Qwen 2.5 1.5B Instruct** *(MLX Q4)* | 69 tokens *(vs 64 MLX)* | 48.8 tok/s (20.5 ms) | **51.3 tok/s** (19.51 ms) | **+5.1% faster** |
| **Qwen 2.5 1.5B Instruct** *(MLX Q4)* | 208 / 313 tokens *(vs 255 MLX)* | 49.5 tok/s (20.2 ms) | **51.2 / 49.5 tok/s** (19.54 / 20.20 ms) | **Parity / +3.4%** |
| **Qwen 2.5 0.5B** *(synthetic Q4 speed check)* | 69 / 208 / 313 tokens | — | **121.4 / 118.8 / 115.8 tok/s** (8.24–8.63 ms) | **Baseline** |

### 2. Prompt Prefill Throughput & Latency (Time To First Token — TTFT)

| Model | Context Length | KriyaRT Prior Prefill | KriyaRT v0.3.0 (Live M1) | Apple MLX (0.29.3 Ref) |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen 2.5 3B Instruct** | 69 tok *(vs 64 MLX)* | 921.9 ms (74.8 tok/s) | **613.5 ms (112.5 tok/s)** | 188.8 tok/s *(338.9 ms)* |
| **Qwen 2.5 3B Instruct** | 208 tok *(vs 255 MLX)* | 1687.7 ms (123.2 tok/s) | **1189.9 ms (174.8 tok/s)** | 287.0 tok/s *(888.6 ms)* |
| **Qwen 2.5 3B Instruct** | 313 tok *(vs 512 MLX)* | 2140.3 ms (146.2 tok/s) | **1499.0 ms (208.8 tok/s)** | 287.0 tok/s *(1784.0 ms)* |
| **Qwen 2.5 1.5B Instruct** | 69 tok *(vs 64 MLX)* | 440.4 ms (156.7 tok/s) | **296.5 ms (232.7 tok/s)** | 345.4 tok/s *(185.3 ms)* |
| **Qwen 2.5 1.5B Instruct** | 208 tok *(vs 255 MLX)* | 801.8 ms (259.4 tok/s) | **571.8 ms (363.7 tok/s)** | 531.2 tok/s *(480.0 ms)* |
| **Qwen 2.5 1.5B Instruct** | 313 tokens | 1028.5 ms (304.3 tok/s) | **719.0 ms (435.4 tok/s)** | — |
| **Qwen 2.5 0.5B** *(synthetic Q4)* | 69 / 208 / 313 tok | 129.9 / 255.2 / 343.6 ms | **87.8 / 180.9 / 243.2 ms (785.5–1287.0 tok/s)** | — |

> [!NOTE]
> **Understanding the v0.3.0 Prefill Speedup:** Replacing `64×32` (`20.5 KB` SRAM) prefill kernels with `64×64×32` (`8.96 KB` SRAM, 3 threadgroups/core) aligned Q4 GEMMs, aligned split-QKV projections, `bsr_paged_gqa_prefill_stage1_bq8` GQA prefill, and single-command-buffer dispatch up to 512 tokens improved M1 prefill by **+40% to +50%** across all tested Qwen2.5 models, narrowing the remaining gap to MLX (`~1.2×–1.7×`) purely in custom Metal GEMM compute density. *(Prior v0.2.0 M1 reference runs also recorded Gemma 2 2B at 22.6 tok/s decode / 208.1 tok/s prefill and SmolLM2 135M at 106.8 tok/s decode.)*

### 3. Apple Silicon Hardware Compatibility Matrix

| Hardware Generation | Memory Configurations | Validation Status | Verification Evidence |
| :--- | :---: | :---: | :--- |
| **Apple M1 / M1 Pro / Max / Ultra** | 8 GB – 128 GB Unified | :white_check_mark: **Primary Validation Target** | Full test suite passing + real weights (Qwen 0.5B/3B, Gemma 2 2B) |
| **Apple M2 / M2 Pro / Max / Ultra** | 8 GB – 192 GB Unified | ⚙️ **Architecture Compatible** | Pending physical lab report; identical unified ISA |
| **Apple M3 / M3 Pro / Max** | 8 GB – 128 GB Unified | ⚙️ **Architecture Compatible** | Metal 3 dynamic caching compatible; pending report |
| **Apple M4 / M4 Pro / Max** | 16 GB – 128 GB Unified | ⚙️ **Architecture Compatible** | ARMv9.2-A / Metal 3.1 compatible; pending report |

---

## 🚀 Key Architectural Innovations

### 1. In-Register Fused Gate+Up SwiGLU Kernel
Standard inference frameworks materialize intermediate Gate and Up tensors in DRAM before launching a separate binary elementwise multiplication kernel. KriyaRT dispatches `q4_g64_decode_fused_gate_up_swiglu_sub16`:
* Lane 0..15 computes the Gate projection; Lane 16..31 computes the Up projection in the **same SIMDgroup**.
* `simd_shuffle_down(acc, 16u)` performs the cross-lane activation transfer directly through register interconnects, applying `x / (1 + exp(-x))` with **zero global memory round-trips**.

### 2. Block-Sparse Row (BSR) Paged Radix KV Cache
* 16-token physical KV pages are allocated and tracked by an atomic block manager.
* Multi-turn conversations and shared system prompts automatically reuse KV cache branches via Copy-on-Write (CoW) radix tree prefix sharing.
* Vectorized `bq8` prefill attention processes 8 query tokens per SIMD threadgroup with online softmax kept strictly within threadgroup SRAM.

### 3. Direct Hub Checkpoint Ingestion
No separate offline conversion utility is required:
```bash
./kriya-server --model ~/.cache/huggingface/hub/models--mlx-community--Qwen2.5-3B-Instruct-4bit/snapshots/...
```
KriyaRT automatically detects MLX `.weight` + `.scales` + `.biases` triplets and repacks them into contiguous GPU buffers at load time, while pre-packed unified `Q4_G64` checkpoints bind directly. Layer normalizations are dynamically cast to native BF16 with zero CPU conversion latency.

---

## 📦 Quick Start in 60 Seconds

### Option A: Install via Homebrew

*(Note: Homebrew formula is tracked at `packaging/homebrew/kriya.rb`. Public tap configuration `RISHI5991/tap` is being provisioned alongside v0.3.0 release artifacts).*

```bash
# Add tap and install precompiled release binary
brew install RISHI5991/tap/kriya

# Check installation
kriya-server --version
```

### Option B: Download Standalone Release Tarball

Precompiled Apple Silicon release binaries (`aarch64-apple-darwin` with SHA-256 verification) are available on the [Releases](https://github.com/RISHI5991/kriya-rt/releases) page:

```bash
# Download and unpack
curl -L -O https://github.com/RISHI5991/kriya-rt/releases/download/v0.3.0/kriya-rt-v0.3.0-aarch64-apple-darwin.tar.gz
tar -xvf kriya-rt-v0.3.0-aarch64-apple-darwin.tar.gz
cd kriya-rt-v0.3.0-aarch64-apple-darwin/bin

./kriya-server --help
```

### Option C: Build from Source

**Prerequisites:** macOS on Apple Silicon, Xcode Command Line Tools (`xcode-select --install`), and Rust 1.85+ (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`).

```bash
git clone https://github.com/RISHI5991/kriya-rt.git
cd kriya-rt

# Build optimized release binary
cargo build --release --target aarch64-apple-darwin -p kriya-server
```

---

## 💻 Usage & Serving

### 1. Interactive CLI Text Generation

```bash
./target/aarch64-apple-darwin/release/kriya-server \
  --model ~/.cache/huggingface/hub/models--mlx-community--Qwen2.5-3B-Instruct-4bit/snapshots/... \
  --prompt "Explain why Apple Silicon unified memory is fast in two sentences." \
  --max-tokens 64 \
  --temperature 0.0
```

### 2. OpenAI-Compatible Local Serving

Launch the high-performance local server:

```bash
./target/aarch64-apple-darwin/release/kriya-server \
  --model ~/.cache/huggingface/hub/models--mlx-community--Qwen2.5-3B-Instruct-4bit/snapshots/... \
  --host 127.0.0.1 \
  --port 8080
```

#### Query via `curl` (Streaming SSE):

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-3b-instruct",
    "messages": [
      {"role": "system", "content": "You are a concise, helpful assistant."},
      {"role": "user", "content": "How do SIMDgroup operations work in Metal?"}
    ],
    "stream": true,
    "temperature": 0.0,
    "max_tokens": 128
  }'
```

#### Query via Python (`openai` SDK):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="kriya-local")

stream = client.chat.completions.create(
    model="qwen2.5-3b-instruct",
    messages=[{"role": "user", "content": "Summarize the advantages of Rust over C++."}],
    stream=True,
    max_tokens=150,
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

#### Query via TypeScript / Node.js:

```typescript
import OpenAI from "openai";

const openai = new OpenAI({
  baseURL: "http://127.0.0.1:8080/v1",
  apiKey: "kriya-local",
});

async function main() {
  const stream = await openai.chat.completions.create({
    model: "qwen2.5-3b-instruct",
    messages: [{ role: "user", content: "Write a high-performance Rust function." }],
    stream: true,
  });

  for await (const chunk of stream) {
    process.stdout.write(chunk.choices[0]?.delta?.content || "");
  }
}

main();
```

---

## 🎯 Supported Architectures & Scope

| Model Family | Parameter Sizes | Implementation Status | Features Verified |
| :--- | :---: | :---: | :--- |
| **Qwen 2.5** | 0.5B, 1.5B, 3B | :white_check_mark: **Validated on Apple Silicon** | GQA 8:1, SwiGLU, RoPE, Hugging Face Hub direct fetch |
| **Qwen 2.5** | 7B, 14B, 32B, 72B | ⚙️ **Architecture Ready** | Identical GQA layout; requires 16GB–64GB Unified Memory |
| **Llama 3 / 3.1 / 3.2** | 1B, 3B | :white_check_mark: **Validated on Apple Silicon** | Standard GQA, RoPE |
| **Llama 3 / 3.1** | 8B, 70B | ⚙️ **Architecture Ready** | Standard GQA layout; verified on miniature/synthetic tensors |
| **Gemma 2** | 2B | :white_check_mark: **Validated on Apple Silicon** | 4 RMSNorms/layer, $\sqrt{d}$ scale, dual logit softcapping |
| **Gemma 2** | 9B, 27B | ⚙️ **Architecture Ready** | Pre/post feedforward layernorms, logit softcapping |
| **SmolLM2 / Mistral** | 135M, 7B | :white_check_mark: **Validated on Apple Silicon** | Sliding window, GQA |
| **Spark X / OptiQ** | 4B | 🚧 **In Progress** | Fused `q_k_v_proj` & OptiQ mixed 4/8-bit (See [Roadmap](ROADMAP.md)) |
| **DeepSeek V2 / V3** | 16B, 236B, 671B | 📋 **Planned** | Multi-Head Latent Attention (MLA) (See [Roadmap](ROADMAP.md)) |

---

## 🔬 Reproducing Benchmarks

Verify all numbers independently on your machine:

```bash
# 1. Built-in KriyaRT hardware benchmark (no Python dependencies required)
./target/aarch64-apple-darwin/release/kriya-server \
  --model models/qwen2.5-3b-instruct-mlx-q4 \
  --bench-only

# 2. Run with 2x KV-cache compression (--kv-quant int8)
./target/aarch64-apple-darwin/release/kriya-server \
  --model models/qwen2.5-3b-instruct-mlx-q4 \
  --kv-quant int8 \
  --prompt "Explain unified memory on Apple Silicon in two sentences."

# 3. Side-by-side comparison vs MLX-LM (requires `pip install mlx mlx-lm`)
python3 scripts/bench_vs_mlx.py \
  --kriya-model models/qwen2.5-3b-instruct-mlx-q4 \
  --mlx-model mlx-community/Qwen2.5-3B-Instruct-4bit
```

---

## 🤝 Community & Contributing

We welcome contributors from around the globe! 

* Read our [Contributing Guide](CONTRIBUTING.md) to set up your local development environment.
* Explore our [Roadmap](ROADMAP.md) to pick up milestone targets (MPSGraph prefill, AMX integration, new model kernels).
* Join [Discussions](https://github.com/RISHI5991/kriya-rt/discussions) to propose RFCs, ask questions, or share benchmarks on your Mac hardware.
* Adhere to our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## 📄 License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
