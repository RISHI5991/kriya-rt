# Engineering Invariants

Permanent engineering rules for this repository. All contributors and coding agents must follow every invariant below without exception.

## 1. Target Hardware
- **Primary Target:** Apple Silicon M1–M4 MacBooks with **8–24 GB Unified Memory**.
- Never assume `> 24 GB` RAM. Bound scratch buffers, KV caches, and weight allocations so 4B-class quantized models run comfortably on an 8 GB Mac without swapping.
- Never require M3/M4-only Metal features (e.g., hardware raytracing or dynamic caching assumptions) without a working M1/M2 fallback path.

## 2. Core Stack & Binary Budget
- **Stack:** Pure Rust (**Edition 2024**, **MSRV 1.85**) + handcrafted **Metal Shading Language (MSL 3.1)**.
- **Zero External Runtimes:** Zero Python runtime dependencies and zero C++ wrappers.
- **Single Static Binary:** Keep the stripped release binary `< 25 MB` with `< 50 ms` startup/boot time.

## 3. Fail-Closed Rule
- **Never** silently fall back to synthetic weights, unquantized weights, permissive `.ok()` conversions, or dummy outputs when a tensor, shape, dtype, checksum, or Metal device check fails.
- Always abort cleanly with explicit, actionable diagnostics (e.g., exact missing tensor name, expected vs. actual shape/dtype, or Metal device/compile error).

## 4. Metal Kernel Standards
- **Numerical Parity Test Required:** Every new or modified Metal kernel **MUST** include a Rust unit/integration test comparing GPU outputs against a reference kernel or CPU computation, verifying both max absolute error and **cosine similarity > 0.9999**.
- **Occupancy / SRAM Budget:** Keep threadgroup SRAM `<= 16 KB` for prefill GEMMs so M1/M2 GPUs maintain `>= 2` threadgroups/core occupancy.
- **Page Alignment:** Respect **16 KB Apple Silicon page alignment** for `mmap()` zero-copy weight buffers and Metal buffer bindings.

## 5. Mandatory Verification Gate
Before finishing **ANY** task, run and pass all three checks after your final edit:
1. `cargo fmt --all --check`
2. `cargo clippy --workspace --all-targets --locked -- -D warnings`
3. `KRIYA_REQUIRE_METAL=1 cargo test --workspace --locked` *(update to `VYOM_REQUIRE_METAL=1` after Step 2 rename)*

## 6. Repository Hygiene
- **Never** commit `.audit/` or temporary benchmark/scratch artifacts.
- Keep `.audit/` ignored in `.gitignore`.
