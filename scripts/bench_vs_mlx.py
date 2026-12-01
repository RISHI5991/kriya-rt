#!/usr/bin/env python3
"""Head-to-head benchmark runner comparing KriyaRT vs MLX-LM on Apple Silicon."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def run_kriyart(kriya_model: str, out_json: Path) -> dict:
    cmd = [
        "cargo",
        "run",
        "--release",
        "-p",
        "kriya-server",
        "--",
        "--model",
        kriya_model,
        "--bench-only",
        "--benchmark-json",
        str(out_json),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text())


def run_mlx(mlx_model: str, prompt: str, max_tokens: int) -> str:
    cmd = [
        "python3",
        "-m",
        "mlx_lm.generate",
        "--model",
        mlx_model,
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--verbose",
        "True",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.stdout + "\n" + res.stderr


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark KriyaRT vs MLX-LM")
    parser.add_argument("--kriya-model", required=True, help="Local KriyaRT Q4 model dir")
    parser.add_argument("--mlx-model", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "kriya_bench.json"
        report = run_kriyart(args.kriya_model, out_json)
        print("\n=== KriyaRT Summary ===")
        for s in report.get("samples", []):
            print(
                f"ctx={s['prompt_tokens']:4d} | TTFT={s['ttft_ms']:7.2f} ms "
                f"({s['prefill_tokens_per_second']:7.1f} tok/s) | "
                f"Decode={s['decode_tokens_per_second']:7.1f} tok/s ({s['tpot_ms']:.2f} ms/tok)"
            )

        print("\n=== MLX-LM Summary ===")
        print(run_mlx(args.mlx_model, "Explain unified memory on Apple Silicon.", args.max_tokens))


if __name__ == "__main__":
    main()
