class Vyom < Formula
  desc "Ultra-high-throughput native Metal inference engine for frontier LLMs on Apple Silicon"
  homepage "https://github.com/RISHI5991/vyom-rt"
  version "0.3.0"
  license "Apache-2.0"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/RISHI5991/vyom-rt/releases/download/v0.3.0/vyom-rt-v0.3.0-aarch64-apple-darwin.tar.gz"
      sha256 "a0ca4b7276ce3ffb731abe8bf4107a5e3b6106b4ae5ef9f913dbbab5b19e0441"
    end
  end

  depends_on :macos
  depends_on arch: :arm64

  def install
    bin.install "bin/vyom"
    bin.install "bin/vyom-convert"
    doc.install "README.md"
  end

  def caveats
    <<~EOS
      Vyom is optimized specifically for Apple Silicon Unified Memory.
      
      Quick Start:
        # Run inference directly on any local Hugging Face or MLX checkpoint:
        vyom --model ~/.cache/huggingface/hub/models--mlx-community--Qwen2.5-3B-Instruct-4bit/snapshots/... --prompt "What is Apple Silicon?"

        # Serve OpenAI-compatible API locally on port 8080:
        vyom --model <model_directory> --port 8080
    EOS
  end

  test do
    system "#{bin}/vyom", "--version"
  end
end
