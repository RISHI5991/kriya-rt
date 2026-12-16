#!/usr/bin/env python3
"""
KriyaRT Step 1 Baseline Benchmark Harness (4-Metric Suite).

Zero MLX/PyTorch dependencies — uses Python stdlib + compiled release `kriya-server`
over OpenAI-compatible HTTP SSE (`/v1/chat/completions`) wrapped in `/usr/bin/time -l`.

Metrics captured per model:
  1. Single-request decode (tok/s & TPOT ms) at prompt lengths 128, 1024, 2048
  2. Cold prefill (tok/s & TTFT ms) at prompt lengths 128, 1024, 2048
  3. Cached Radix prefix replay TTFT (ms): exact 1024-tok replay + 64-tok turn append
  4. 4x concurrent aggregate decode (tok/s across 4 parallel SSE streams)
     + OS peak physical footprint (bytes), max RSS (bytes), and macOS swap delta
"""

import argparse
import concurrent.futures
import datetime
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODELS: List[Dict[str, Any]] = [
    {
        "label": "Qwen2.5-1.5B-Instruct-4bit",
        "path": "/Users/rishisharma/.cache/huggingface/hub/models--mlx-community--Qwen2.5-1.5B-Instruct-4bit/snapshots",
        "ctx_size": 4096,
        "kv_quant": "bf16",
        "prompt_lengths": [128, 1024, 2048],
    },
    {
        "label": "Qwen2.5-3B-Instruct-4bit",
        "path": "/Users/rishisharma/.cache/huggingface/hub/models--mlx-community--Qwen2.5-3B-Instruct-4bit/snapshots",
        "ctx_size": 4096,
        "kv_quant": "bf16",
        "prompt_lengths": [128, 1024, 2048],
    },
    {
        "label": "Spark-X2.5-4B-OptiQ-4bit (INT8 KV)",
        "path": "/Users/rishisharma/.cache/huggingface/hub/models--mlx-community--Spark-X2.5-4B-OptiQ-4bit/snapshots",
        "ctx_size": 4096,
        "kv_quant": "int8",
        "prompt_lengths": [128, 1024, 2048],
    },
    {
        "label": "Spark-X2.5-4B-OptiQ-4bit (BF16 KV Spot-Check)",
        "path": "/Users/rishisharma/.cache/huggingface/hub/models--mlx-community--Spark-X2.5-4B-OptiQ-4bit/snapshots",
        "ctx_size": 2048,
        "kv_quant": "bf16",
        "prompt_lengths": [128, 1024],
        "spot_check_only": True,
    },
]

FILLER_PARAGRAPH = (
    "Apple Silicon unified memory allows the CPU and GPU to share zero-copy buffers across "
    "high-bandwidth LPDDR channels without discrete PCIe transfers. Quantized 4-bit weights, "
    "Block-Sparse Row paged KV caches, and SIMDgroup reductions accelerate local LLM inference. "
)


def resolve_snapshot_dir(path_str: str) -> Path:
    p = Path(path_str)
    if (p / "config.json").is_file():
        return p
    if p.is_dir():
        snaps = sorted([d for d in p.iterdir() if d.is_dir() and (d / "config.json").is_file()])
        if snaps:
            return snaps[-1]
    raise FileNotFoundError(f"Could not find snapshot directory with config.json under: {path_str}")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get_sysctl_swap_used_bytes() -> Optional[int]:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        # Example: total = 2048.00M  used = 123.50M  free = 1924.50M  (encrypted)
        m = re.search(r"used\s*=\s*([0-9.]+)([KMGTP])?", out)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2) or "B"
        mult = {"B": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}[unit]
        return int(val * mult)
    except Exception:
        return None


def parse_time_l_stderr(stderr_text: str) -> Dict[str, Optional[int]]:
    def extract_int(pattern: str) -> Optional[int]:
        m = re.search(pattern, stderr_text)
        return int(m.group(1)) if m else None

    return {
        "max_rss_bytes": extract_int(r"(\d+)\s+maximum resident set size"),
        "peak_memory_footprint_bytes": extract_int(r"(\d+)\s+peak memory footprint"),
        "time_l_swaps": extract_int(r"(\d+)\s+swaps"),
    }


def fetch_metrics(port: int) -> Dict[str, int]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as resp:
        text = resp.read().decode("utf-8")
    out: Dict[str, int] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = int(float(parts[1]))
            except ValueError:
                pass
    return out


def wait_for_server_ready(proc: subprocess.Popen, port: int, timeout_s: float = 180.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"kriya-server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"kriya-server did not become healthy within {timeout_s}s")


def start_server(
    binary: Path, model_dir: Path, port: int, ctx_size: int, kv_quant: str
) -> Tuple[subprocess.Popen, int]:
    cmd = [
        "/usr/bin/time",
        "-l",
        str(binary),
        "--model",
        str(model_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
    ]
    if kv_quant.lower() == "int8":
        cmd.extend(["--kv-quant", "int8"])
    swap_before = get_sysctl_swap_used_bytes() or 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    wait_for_server_ready(proc, port)
    return proc, swap_before


def stop_server(proc: subprocess.Popen, swap_before: int) -> Dict[str, Optional[int]]:
    proc.send_signal(signal.SIGINT)
    try:
        _, stderr_text = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        _, stderr_text = proc.communicate(timeout=10)
    swap_after = get_sysctl_swap_used_bytes() or swap_before
    stats = parse_time_l_stderr(stderr_text)
    stats["sysctl_swap_delta_bytes"] = max(0, swap_after - swap_before)
    return stats


def probe_prompt_tokens(port: int, prompt: str) -> int:
    body = json.dumps(
        {
            "model": "bench",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return int(data["usage"]["prompt_tokens"])


def build_prompt_of_length(port: int, target_tokens: int, unique_tag: str) -> Tuple[str, int]:
    words = (FILLER_PARAGRAPH * 80).split()
    lo, hi = 1, min(len(words), target_tokens * 2 + 64)
    best_text = unique_tag
    best_toks = probe_prompt_tokens(port, best_text)
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = f"[{unique_tag}] " + " ".join(words[:mid])
        toks = probe_prompt_tokens(port, cand)
        if abs(toks - target_tokens) < abs(best_toks - target_tokens):
            best_text = cand
            best_toks = toks
        if toks == target_tokens:
            return cand, toks
        elif toks < target_tokens:
            lo = mid + 1
        else:
            hi = mid - 1
    return best_text, best_toks


def stream_chat_request(
    port: int, prompt: str, max_tokens: int
) -> Dict[str, Any]:
    payload = json.dumps(
        {
            "model": "bench",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunks = 0
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err_body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err_body}")

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        if t_first is None:
            t_first = time.perf_counter()
        chunks += 1
    t_end = time.perf_counter()
    conn.close()

    if t_first is None:
        t_first = t_end
    return {
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
        "sse_chunks": chunks,
    }


def run_single_prompt_bench(
    port: int, prompt: str, max_tokens: int
) -> Dict[str, float]:
    before = fetch_metrics(port)
    res = stream_chat_request(port, prompt, max_tokens)
    after = fetch_metrics(port)

    prompt_tokens = max(
        1,
        after.get("kriya_prompt_tokens_total", 0)
        - before.get("kriya_prompt_tokens_total", 0),
    )
    completion_tokens = max(
        1,
        after.get("kriya_completion_tokens_total", 0)
        - before.get("kriya_completion_tokens_total", 0),
    )

    ttft_s = max(1e-6, res["t_first"] - res["t_start"])
    decode_s = max(1e-6, res["t_end"] - res["t_first"])
    decode_tokens = max(1, completion_tokens - 1) if completion_tokens > 1 else 1

    return {
        "prompt_tokens": float(prompt_tokens),
        "completion_tokens": float(completion_tokens),
        "ttft_ms": ttft_s * 1000.0,
        "prefill_tok_per_s": prompt_tokens / ttft_s,
        "tpot_ms": (decode_s * 1000.0) / decode_tokens,
        "decode_tok_per_s": decode_tokens / decode_s,
        "total_time_ms": (res["t_end"] - res["t_start"]) * 1000.0,
    }


def benchmark_model(binary: Path, spec: Dict[str, Any], max_tokens: int) -> Dict[str, Any]:
    model_dir = resolve_snapshot_dir(spec["path"])
    ctx_size = int(spec["ctx_size"])
    kv_quant = str(spec["kv_quant"])
    prompt_lengths = list(spec["prompt_lengths"])
    spot_check_only = bool(spec.get("spot_check_only", False))

    print(f"\n=== Benchmarking {spec['label']} (ctx={ctx_size}, kv={kv_quant}) ===", flush=True)

    # First spin up server briefly to calibrate exact prompt strings matching 128/1024/2048 tokens
    cal_port = pick_free_port()
    cal_proc, cal_swap = start_server(binary, model_dir, cal_port, ctx_size, kv_quant)
    prompts: Dict[int, Tuple[str, int]] = {}
    try:
        for plen in prompt_lengths:
            prompts[plen] = build_prompt_of_length(cal_port, plen, f"cold-{plen}-{int(time.time())}")
            print(f"  Calibrated prompt target={plen} -> actual={prompts[plen][1]} tok", flush=True)
        radix_base_text, radix_base_toks = build_prompt_of_length(cal_port, 1024, f"radix-{int(time.time())}")
        radix_turn_text, radix_turn_toks = build_prompt_of_length(cal_port, 1024 + 64, f"radix-{int(time.time())}")
        # Ensure turn-append shares exact radix_base_text prefix
        extra_words = " ".join(FILLER_PARAGRAPH.split()[:128])
        # Binary search extra words appended to radix_base_text for +64 tokens
        wlist = (FILLER_PARAGRAPH * 8).split()
        lo, hi = 1, min(len(wlist), 160)
        best_turn = radix_base_text + " Continue."
        best_turn_toks = probe_prompt_tokens(cal_port, best_turn)
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = radix_base_text + " " + " ".join(wlist[:mid])
            toks = probe_prompt_tokens(cal_port, cand)
            if abs(toks - (radix_base_toks + 64)) < abs(best_turn_toks - (radix_base_toks + 64)):
                best_turn = cand
                best_turn_toks = toks
            if toks == radix_base_toks + 64:
                best_turn = cand
                best_turn_toks = toks
                break
            elif toks < radix_base_toks + 64:
                lo = mid + 1
            else:
                hi = mid - 1
        radix_turn_text, radix_turn_toks = best_turn, best_turn_toks
    finally:
        stop_server(cal_proc, cal_swap)

    # Fresh server instance under /usr/bin/time -l for clean cold prefill + decode + radix + concurrency
    port = pick_free_port()
    proc, swap_before = start_server(binary, model_dir, port, ctx_size, kv_quant)

    length_metrics: List[Dict[str, Any]] = []
    radix_metrics: Dict[str, Any] = {}
    concurrent_metrics: Dict[str, Any] = {}

    try:
        # Warm 1 tiny token decode so Metal JIT pipeline compilation is isolated OR record raw first-cold?
        # Keep true cold prefill on fresh prompts, after a 1-token server health/warmup check:
        _ = stream_chat_request(port, "Warmup.", 2)

        for plen in prompt_lengths:
            ptext, actual_toks = prompts[plen]
            # Cold prefill + single-request decode measurement
            m = run_single_prompt_bench(port, ptext, max_tokens)
            m["target_prompt_tokens"] = plen
            m["calibrated_prompt_tokens"] = actual_toks
            length_metrics.append(m)
            print(
                f"  [len={int(m['prompt_tokens'])}] Prefill: {m['prefill_tok_per_s']:.1f} tok/s "
                f"(TTFT {m['ttft_ms']:.1f} ms) | Decode: {m['decode_tok_per_s']:.1f} tok/s "
                f"(TPOT {m['tpot_ms']:.2f} ms)",
                flush=True,
            )

        if not spot_check_only:
            # Metric 3: Cached Radix prefix replay (cold -> exact replay -> +64-token turn append)
            r_cold = run_single_prompt_bench(port, radix_base_text, 8)
            r_exact = run_single_prompt_bench(port, radix_base_text, 8)
            r_append = run_single_prompt_bench(port, radix_turn_text, 8)
            radix_metrics = {
                "prefix_tokens": int(r_cold["prompt_tokens"]),
                "turn_append_total_tokens": int(r_append["prompt_tokens"]),
                "cold_ttft_ms": r_cold["ttft_ms"],
                "exact_replay_ttft_ms": r_exact["ttft_ms"],
                "turn_append_64_ttft_ms": r_append["ttft_ms"],
            }
            print(
                f"  [Radix 1024] cold={r_cold['ttft_ms']:.1f} ms | "
                f"exact_replay={r_exact['ttft_ms']:.1f} ms | "
                f"+64_append={r_append['ttft_ms']:.1f} ms",
                flush=True,
            )

            # Metric 4: 4x concurrent aggregate decode (4 parallel HTTP SSE streams)
            conc_prompts = [prompts[prompt_lengths[0]][0] + f" Variant {i}." for i in range(4)]
            before_conc = fetch_metrics(port)
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(stream_chat_request, port, cp, max_tokens) for cp in conc_prompts]
                conc_runs = [f.result() for f in futs]
            t1 = time.perf_counter()
            after_conc = fetch_metrics(port)

            total_gen = max(
                1,
                after_conc.get("kriya_completion_tokens_total", 0)
                - before_conc.get("kriya_completion_tokens_total", 0),
            )
            wall_s = max(1e-6, t1 - t0)
            decode_window_s = max(1e-6, max(r["t_end"] for r in conc_runs) - min(r["t_first"] for r in conc_runs))
            concurrent_metrics = {
                "concurrency": 4,
                "total_completion_tokens": total_gen,
                "wall_time_s": wall_s,
                "decode_window_s": decode_window_s,
                "aggregate_end_to_end_tok_per_s": total_gen / wall_s,
                "aggregate_decode_tok_per_s": max(1, total_gen - 4) / decode_window_s,
            }
            print(
                f"  [4x Concurrent] agg_decode={concurrent_metrics['aggregate_decode_tok_per_s']:.1f} tok/s "
                f"(e2e={concurrent_metrics['aggregate_end_to_end_tok_per_s']:.1f} tok/s)",
                flush=True,
            )
    finally:
        mem_stats = stop_server(proc, swap_before)
        print(
            f"  [Memory] peak_footprint={mem_stats.get('peak_memory_footprint_bytes')} B | "
            f"max_rss={mem_stats.get('max_rss_bytes')} B | "
            f"swaps={mem_stats.get('time_l_swaps')} (sysctl_delta={mem_stats.get('sysctl_swap_delta_bytes')} B)",
            flush=True,
        )

    return {
        "label": spec["label"],
        "model_dir": str(model_dir),
        "ctx_size": ctx_size,
        "kv_quant": kv_quant,
        "lengths": length_metrics,
        "radix_prefix_replay": radix_metrics,
        "concurrent_4x": concurrent_metrics,
        "memory": mem_stats,
    }


def render_markdown_table(results: List[Dict[str, Any]]) -> str:
    lines = [
        "| Model | KV | Prompt | Cold Prefill (tok/s / TTFT ms) | Decode (tok/s / TPOT ms) | Radix Replay (cold / exact / +64 ms) | 4x Conc Decode (tok/s) | Peak Footprint (GiB) | Swaps |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        kv = r["kv_quant"].upper()
        peak_b = r["memory"].get("peak_memory_footprint_bytes")
        peak_gib = f"{peak_b / (1024**3):.2f}" if peak_b else "n/a"
        swaps = r["memory"].get("time_l_swaps")
        swaps_s = str(swaps) if swaps is not None else "n/a"
        rad = r.get("radix_prefix_replay") or {}
        rad_s = (
            f"{rad['cold_ttft_ms']:.1f} / {rad['exact_replay_ttft_ms']:.1f} / {rad['turn_append_64_ttft_ms']:.1f}"
            if rad
            else "—"
        )
        conc = r.get("concurrent_4x") or {}
        conc_s = f"{conc['aggregate_decode_tok_per_s']:.1f}" if conc else "—"
        for idx, lm in enumerate(r["lengths"]):
            lines.append(
                f"| {r['label'] if idx == 0 else '↳'} | {kv} | {int(lm['prompt_tokens'])} | "
                f"{lm['prefill_tok_per_s']:.1f} / {lm['ttft_ms']:.1f} | "
                f"{lm['decode_tok_per_s']:.1f} / {lm['tpot_ms']:.2f} | "
                f"{rad_s if idx == 0 else '—'} | {conc_s if idx == 0 else '—'} | "
                f"{peak_gib if idx == 0 else '—'} | {swaps_s if idx == 0 else '—'} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="KriyaRT 4-Metric Baseline Benchmark")
    parser.add_argument(
        "--binary",
        default="./target/aarch64-apple-darwin/release/kriya-server",
        help="Path to compiled kriya-server release binary",
    )
    parser.add_argument(
        "--output",
        default="benchmarks/baseline_v0_3_0_m1_8gb.json",
        help="Output JSON report path",
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    binary = Path(args.binary)
    if not binary.is_file():
        raise FileNotFoundError(f"Release binary not found at {binary}")

    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()

    model_results = []
    for spec in DEFAULT_MODELS:
        model_results.append(benchmark_model(binary, spec, args.max_tokens))

    report = {
        "schema_version": 1,
        "git_sha": git_sha,
        "measured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {
            "chip": chip,
            "unified_memory_bytes": mem_bytes,
            "unified_memory_gb": round(mem_bytes / (1024**3), 2),
        },
        "models": model_results,
        "markdown_table": render_markdown_table(model_results),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved JSON report to {out_path}\n")
    print(report["markdown_table"])


if __name__ == "__main__":
    main()
