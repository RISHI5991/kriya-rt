class Vyom < Formula
  desc "Ultra-high-throughput native Metal inference engine for frontier LLMs on Apple Silicon"
  homepage "https://github.com/RISHI5991/vyom-rt"
  version "0.4.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/RISHI5991/vyom-rt/releases/download/v0.4.0/vyom-v0.4.0-aarch64-apple-darwin.tar.gz"
      sha256 "3f535865c38b8db33652b60fded2ffcf712b461848b21319d150d20674d63b03"
    end
  end

  depends_on :macos
  depends_on arch: :arm64

  def install
    bin.install "vyom"
    doc.install "README.md"
  end

  def caveats
    <<~EOS
      Vyom is optimized specifically for Apple Silicon Unified Memory.

      Quick Start:
        # Serve any Hugging Face repo ID or local MLX/Q4/GGUF checkpoint:
        vyom serve --model mlx-community/Qwen2.5-3B-Instruct-4bit

        # Connect Claude Code to the running server:
        vyom claude

        # Open the live telemetry & chat dashboard:
        http://127.0.0.1:8080/
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/vyom --version")
  end
end
