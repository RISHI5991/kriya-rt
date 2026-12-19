//! Production Vyom Server CLI & Binary Entrypoint.
//!
//! - Supports `--model <local_dir_or_hf_repo>` and `--arch <llama|qwen3|mistral|gemma2|deepseek>`
//! - Decoupled HTTP router creation and ORCA batch execution.

use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;
use vyom_core::descriptor::ModelArchDescriptor;
use vyom_core::hardware::{
    DEFAULT_AUTO_MAX_CONTEXT_TOKENS, DEFAULT_KV_BLOCK_TOKENS, MIN_KV_BLOCKS, MemoryBudgetInputs,
    MemoryBudgetPlan, detect_host_unified_memory_bytes, estimate_checkpoint_weight_bytes,
    kv_bytes_per_block, parse_byte_size,
};
use vyom_core::quantizer::HuggingFaceModelConfig;
use vyom_kv::ssd_cache::{default_ssd_cache_dir, expand_cache_path};
use vyom_metal::encoder::MetalExecutor;
use vyom_server::hub_fetcher;
use vyom_server::runtime::{EngineRuntime, EngineRuntimeOptions, orca_batch_worker_loop};
use vyom_server::server::{ServerHandle, ServerMetrics, create_app};

fn flag_value(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let Some(idx) = args.iter().position(|a| a == flag) else {
        return Ok(None);
    };
    let val = args
        .get(idx + 1)
        .ok_or_else(|| format!("{flag} requires a value"))?;
    Ok(Some(val.clone()))
}

fn parse_context_override(args: &[String]) -> Result<Option<u32>, String> {
    let raw = match flag_value(args, "--max-context")? {
        Some(v) => Some(v),
        None => flag_value(args, "--ctx-size")?,
    };
    let Some(raw) = raw else {
        return Ok(None);
    };
    let parsed = parse_byte_size(&raw)?;
    if parsed == 0 {
        return Err("--max-context / --ctx-size must be greater than 0".into());
    }
    Ok(Some(parsed.min(u32::MAX as u64) as u32))
}

fn parse_kv_quant_int8(args: &[String]) -> Result<bool, String> {
    let Some(raw) = flag_value(args, "--kv-quant")? else {
        return Ok(false);
    };
    if raw.eq_ignore_ascii_case("int8") {
        Ok(true)
    } else if raw.eq_ignore_ascii_case("bf16") {
        Ok(false)
    } else {
        Err(format!(
            "unsupported --kv-quant '{raw}' (expected 'bf16' or 'int8')"
        ))
    }
}

fn looks_like_local_path(raw: &str) -> bool {
    raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw == "."
        || raw == ".."
        || raw.starts_with('~')
        || raw.contains('\\')
}

fn resolve_display_model_name(raw_arg: &str, fetched_from_hub: bool) -> Option<String> {
    let trimmed = raw_arg.trim();
    if trimmed.is_empty() {
        return None;
    }
    if fetched_from_hub {
        return Some(trimmed.to_string());
    }
    let path = std::path::Path::new(trimmed);
    path.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::fs::canonicalize(path)
                .ok()
                .and_then(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_string))
                .filter(|s| !s.is_empty())
        })
}

fn dir_safetensors_bytes(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum()
}

#[tokio::main]
async fn main() {
    let mut args: Vec<String> = std::env::args().collect();

    if let Some(subcmd) = args.get(1).map(|s| s.as_str()) {
        use vyom_server::launchers::{AgentKind, run_launcher};
        let agent_kind = match subcmd {
            "claude" => Some(AgentKind::Claude),
            "opencode" => Some(AgentKind::Opencode),
            "codex" => Some(AgentKind::Codex),
            "hermes" => Some(AgentKind::Hermes),
            _ => None,
        };
        if let Some(kind) = agent_kind {
            std::process::exit(run_launcher(kind, &args[2..]));
        }
        if subcmd == "serve" {
            args.remove(1);
        }
    }

    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("vyom {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Vyom Server {}", env!("CARGO_PKG_VERSION"));
        println!("High-throughput native Apple Silicon LLM inference engine\n");
        println!("Usage:");
        println!("  vyom serve --model <local_checkpoint_dir_or_hf_repo> [options]");
        println!("  vyom --model <local_checkpoint_dir_or_hf_repo> [options]");
        println!("  vyom <claude|opencode|codex|hermes> [launcher options] [-- <extra args...>]\n");
        println!("Subcommands:");
        println!(
            "  serve                    Start the local HTTP/SSE inference server + dashboard"
        );
        println!("  claude                   Launch Claude Code pointed at a running Vyom server");
        println!("  opencode                 Launch OpenCode pointed at a running Vyom server");
        println!("  codex                    Launch Codex CLI pointed at a running Vyom server");
        println!("  hermes                   Launch Hermes pointed at a running Vyom server\n");
        println!("Server Options:");
        println!("  --model <path_or_repo>   Local model directory or Hugging Face Hub repository");
        println!("  --host <addr>            Host to bind HTTP/OpenAI server (default: 127.0.0.1)");
        println!("  --port <port>            Port to bind HTTP/OpenAI server (default: 8080)");
        println!("  --prompt <text>          Run prompt directly via CLI and exit");
        println!("  --kv-quant <bf16|int8>   Select KV cache precision (default: bf16)");
        println!(
            "  --max-memory <size>      Cap working-set budget (e.g. 6G, 4096M); fail closed if <64 KV blocks"
        );
        println!(
            "  --max-context <tokens>   Cap KV context capacity (supports K suffix, e.g. 32K)"
        );
        println!("  --ctx-size <tokens>      Backward-compatible alias for --max-context");
        println!(
            "  --persistent-cache       Enable persistent SSD Radix prefix cache (default: off)"
        );
        println!(
            "  --max-cache-disk <size>  Maximum SSD cache disk usage (default: 8G; 0 disables)"
        );
        println!(
            "  --cache-dir <path>       SSD cache directory (default: ~/.cache/vyom/kv_cache)"
        );
        println!("  --prompt-lookup          Enable O(1) prompt-lookup speculative decoding");
        println!("  --dflash-draft <path>    Enable DFlash 2 block-diffusion speculative decoding");
        println!("  --draft-weights <path>   Enable EAGLE speculative decoding with draft head");
        println!(
            "  --allow-untrained-draft  Allow loading untrained EAGLE draft head (is_trained=0)"
        );
        println!("  --max-tokens <n>         Maximum tokens to generate (default: 256)");
        println!("  --temperature <val>      Sampling temperature (default: 0.7)");
        println!("  --top-p <val>            Nucleus sampling top-p (default: 0.95)");
        println!("  --version, -V            Print version and exit");
        println!("  --help, -h               Print this help message and exit");
        return;
    }

    // 1. Resolve `--model <local_path_or_hf_repo_id>` (downloads all shards via `hub_fetcher` if not local)
    let raw_model_arg = match flag_value(&args, "--model") {
        Ok(Some(v)) if !v.trim().is_empty() => v,
        Ok(Some(_)) => {
            eprintln!("Error: --model requires a non-empty local path or Hugging Face repo ID.");
            std::process::exit(2);
        }
        Ok(None) => {
            eprintln!(
                "Error: Vyom requires --model <local_checkpoint_dir_or_hf_repo> for serving or benchmarking. Synthetic execution is test-only."
            );
            std::process::exit(2);
        }
        Err(err) => {
            eprintln!("Error: {err}");
            std::process::exit(2);
        }
    };

    let requested_path = PathBuf::from(&raw_model_arg);
    let (mut checkpoint_dir, fetched_from_hub) = if requested_path.exists() {
        (requested_path, false)
    } else if looks_like_local_path(&raw_model_arg) {
        eprintln!("Error: local model path '{raw_model_arg}' does not exist.");
        std::process::exit(1);
    } else {
        println!(
            "[Vyom Hub] Model path '{}' not found locally. Fetching from Hugging Face Hub...",
            raw_model_arg
        );
        let dir = hub_fetcher::fetch_hf_model_files(&raw_model_arg)
            .await
            .unwrap_or_else(|err| {
                eprintln!(
                    "Error: failed to fetch model '{raw_model_arg}' from Hugging Face Hub: {err}"
                );
                std::process::exit(1);
            });
        (dir, true)
    };

    let display_model_name = resolve_display_model_name(&raw_model_arg, fetched_from_hub);

    // 2. Auto-compile `config.json` from checkpoint directory if present, otherwise require explicit `--arch`
    let explicit_arch = args
        .windows(2)
        .find(|w| w[0] == "--arch")
        .map(|w| w[1].as_str());

    if checkpoint_dir.is_dir()
        && (checkpoint_dir.join("model.safetensors").is_file()
            || checkpoint_dir
                .join("model.safetensors.index.json")
                .is_file())
    {
        let q4_cache = checkpoint_dir.join(".vyom-q4");
        match vyom_core::quantizer::auto_convert_hf_dir_to_q4(&checkpoint_dir, &q4_cache) {
            Ok(resolved) => {
                if resolved != checkpoint_dir {
                    println!(
                        "[Vyom AutoQuant] Converted BF16/F16/F32 HF checkpoint -> {}",
                        resolved.display()
                    );
                }
                checkpoint_dir = resolved;
            }
            Err(err) => {
                eprintln!(
                    "[Vyom AutoQuant] Auto-conversion skipped ({err}); loading raw checkpoint."
                );
            }
        }
    }

    let config_path = checkpoint_dir.join("config.json");
    let mut desc = if config_path.exists() {
        HuggingFaceModelConfig::from_config_file(&config_path).unwrap_or_else(|err| {
            eprintln!(
                "Error: invalid config.json at '{}': {err}",
                config_path.display()
            );
            std::process::exit(1);
        })
    } else if let Some(arch_arg) = explicit_arch {
        match arch_arg {
            a if a.contains("qwen") => ModelArchDescriptor::qwen3_6_35b_a3b(),
            a if a.contains("mistral") => ModelArchDescriptor::mistral_7b_v0_3(),
            a if a.contains("gemma") => ModelArchDescriptor::gemma_2_9b(),
            a if a.contains("deepseek") => ModelArchDescriptor::deepseek_r1_distill_qwen_7b(),
            _ => ModelArchDescriptor::llama_3_2_3b(),
        }
    } else {
        eprintln!(
            "Error: missing config.json in '{}'. Pass a valid checkpoint directory or specify --arch.",
            checkpoint_dir.display()
        );
        std::process::exit(1);
    };

    if let Some(name) = display_model_name {
        desc.model_name = name;
    }

    if let Some(custom_layers) = args
        .windows(2)
        .find(|w| w[0] == "--layers")
        .and_then(|w| w[1].parse::<usize>().ok())
    {
        if !args.iter().any(|a| a == "--allow-partial-model") {
            eprintln!(
                "Partial-layer execution requires --allow-partial-model and is not a valid model benchmark."
            );
            std::process::exit(2);
        }
        desc.layers.truncate(custom_layers);
    }

    let shader_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.join("kernels").join("metal"))
        .unwrap_or_else(|| PathBuf::from("kernels/metal"));

    let kv_quant_int8 = parse_kv_quant_int8(&args).unwrap_or_else(|err| {
        eprintln!("Vyom: {err}");
        std::process::exit(2);
    });
    let max_memory_override = match flag_value(&args, "--max-memory") {
        Ok(Some(raw)) => Some(parse_byte_size(&raw).unwrap_or_else(|err| {
            eprintln!("Vyom invalid --max-memory: {err}");
            std::process::exit(2);
        })),
        Ok(None) => None,
        Err(err) => {
            eprintln!("Vyom: {err}");
            std::process::exit(2);
        }
    };
    let max_context_override = parse_context_override(&args).unwrap_or_else(|err| {
        eprintln!("Vyom: {err}");
        std::process::exit(2);
    });
    let persistent_cache = args.iter().any(|arg| arg == "--persistent-cache");
    let max_cache_disk_bytes = match flag_value(&args, "--max-cache-disk") {
        Ok(Some(raw)) => parse_byte_size(&raw).unwrap_or_else(|err| {
            eprintln!("Vyom invalid --max-cache-disk: {err}");
            std::process::exit(2);
        }),
        Ok(None) => 8 * 1024 * 1024 * 1024,
        Err(err) => {
            eprintln!("Vyom: {err}");
            std::process::exit(2);
        }
    };
    let cache_dir = match flag_value(&args, "--cache-dir") {
        Ok(Some(raw)) => expand_cache_path(&raw),
        Ok(None) => default_ssd_cache_dir(),
        Err(err) => {
            eprintln!("Vyom: {err}");
            std::process::exit(2);
        }
    };

    let no_speculation = args.iter().any(|arg| arg == "--no-speculation");
    let draft_weights_path = args
        .windows(2)
        .find(|w| w[0] == "--draft-weights")
        .map(|w| PathBuf::from(&w[1]));

    if args.iter().any(|arg| arg == "--allow-untrained-draft") {
        unsafe {
            std::env::set_var("VYOM_ALLOW_UNTRAINED_DRAFT", "1");
        }
    }

    let draft_model_cfg = if !no_speculation {
        args.windows(2)
            .find(|w| w[0] == "--draft-model")
            .map(|w| PathBuf::from(&w[1]))
            .and_then(|dir| {
                HuggingFaceModelConfig::from_config_file(dir.join("config.json"))
                    .ok()
                    .map(|draft_desc| (dir, draft_desc))
            })
    } else {
        None
    };

    let resolved_dflash_dir = if !no_speculation
        && let Some(dflash_path) = args
            .windows(2)
            .find(|w| w[0] == "--dflash-draft")
            .map(|w| PathBuf::from(&w[1]))
    {
        let mut resolved_dir = if dflash_path.exists() {
            dflash_path
        } else {
            let repo_id = dflash_path.to_str().unwrap_or_default();
            println!(
                "[Vyom Hub] DFlash 2 path '{}' not found locally. Fetching from Hugging Face Hub...",
                repo_id
            );
            hub_fetcher::fetch_hf_model_files_with_options(repo_id, false)
                .await
                .unwrap_or_else(|err| {
                    eprintln!("Vyom: failed to fetch --dflash-draft '{repo_id}': {err}");
                    std::process::exit(1);
                })
        };

        if resolved_dir.is_dir()
            && (resolved_dir.join("model.safetensors").is_file()
                || resolved_dir.join("model.safetensors.index.json").is_file())
        {
            let q4_cache = resolved_dir.join(".vyom-q4");
            match vyom_core::quantizer::auto_convert_hf_dir_to_q4(&resolved_dir, &q4_cache) {
                Ok(converted) => {
                    if converted != resolved_dir {
                        println!(
                            "[Vyom AutoQuant] Converted DFlash 2 BF16 checkpoint -> {}",
                            converted.display()
                        );
                    }
                    resolved_dir = converted;
                }
                Err(err) => {
                    eprintln!(
                        "Vyom: DFlash 2 auto-quantization failed for {}: {err}",
                        resolved_dir.display()
                    );
                    std::process::exit(1);
                }
            }
        }
        Some(resolved_dir)
    } else {
        None
    };

    let mut draft_weight_bytes = 0u64;
    let mut draft_scratch_bytes = 0u64;
    let planning_ctx_hint = max_context_override.unwrap_or_else(|| {
        desc.max_position_embeddings.clamp(
            MIN_KV_BLOCKS * DEFAULT_KV_BLOCK_TOKENS,
            DEFAULT_AUTO_MAX_CONTEXT_TOKENS,
        )
    });

    if !no_speculation {
        if let Some(ref dflash_dir) = resolved_dflash_dir {
            draft_weight_bytes =
                draft_weight_bytes.saturating_add(dir_safetensors_bytes(dflash_dir));
        } else if let Some((ref draft_dir, ref draft_desc)) = draft_model_cfg {
            draft_weight_bytes = draft_weight_bytes
                .saturating_add(estimate_checkpoint_weight_bytes(draft_dir, draft_desc));
            draft_scratch_bytes = draft_scratch_bytes.saturating_add(
                MetalExecutor::estimate_scratch_bytes(draft_desc, planning_ctx_hint),
            );
        } else {
            let eagle_path = draft_weights_path
                .clone()
                .unwrap_or_else(|| checkpoint_dir.join("vyom_eagle_draft_v1.bin"));
            if let Ok(meta) = std::fs::metadata(&eagle_path) {
                draft_weight_bytes = draft_weight_bytes.saturating_add(meta.len());
            }
        }
    }

    let model_weight_bytes = estimate_checkpoint_weight_bytes(&checkpoint_dir, &desc);
    let scratch_bytes = MetalExecutor::estimate_scratch_bytes(&desc, planning_ctx_hint)
        .saturating_add(draft_scratch_bytes);
    let kv_bpb = kv_bytes_per_block(&desc, DEFAULT_KV_BLOCK_TOKENS, kv_quant_int8);
    let budget_plan = MemoryBudgetPlan::plan(&MemoryBudgetInputs {
        host_unified_memory_bytes: detect_host_unified_memory_bytes(),
        recommended_working_set_bytes: MetalExecutor::recommended_working_set_bytes(),
        model_weight_bytes,
        draft_weight_bytes,
        scratch_bytes,
        kv_bytes_per_block: kv_bpb,
        kv_quant_int8,
        max_memory_override,
        max_context_override: Some(planning_ctx_hint),
    })
    .unwrap_or_else(|err| {
        eprintln!("Vyom startup failed: {err}");
        std::process::exit(1);
    });
    println!("{}", budget_plan.summary_line());

    let ctx_tokens = budget_plan.max_context_tokens;
    let mut runtime = EngineRuntime::new_with_options(
        desc.clone(),
        &shader_dir,
        &checkpoint_dir,
        draft_weights_path.as_deref(),
        EngineRuntimeOptions {
            num_kv_blocks: budget_plan.num_kv_blocks,
            kv_quant_int8,
            persistent_cache,
            cache_dir: Some(cache_dir.clone()),
            max_cache_disk_bytes,
        },
    )
    .unwrap_or_else(|err| {
        eprintln!("Vyom startup failed: {err}");
        std::process::exit(1);
    });

    if kv_quant_int8 {
        println!("Vyom: INT8 KV-cache quantization ACTIVE (2x KV compression).");
    }
    if persistent_cache && max_cache_disk_bytes > 0 {
        println!(
            "[Vyom SSDCache] Persistent Radix prefix cache ACTIVE at {} (max disk: {:.2} GiB).",
            cache_dir.display(),
            max_cache_disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    if args.iter().any(|arg| arg == "--prompt-lookup") {
        runtime.prompt_lookup = Some(vyom_speculate::prompt_lookup::PromptLookupDrafter::default());
    }

    if let Some((draft_model_dir, draft_desc)) = draft_model_cfg {
        if let Err(err) =
            runtime.enable_draft_model(draft_desc, &shader_dir, &draft_model_dir, ctx_tokens)
        {
            eprintln!("Vyom: failed to load --draft-model: {err}");
        } else {
            println!("Vyom: Two-model speculative drafting ACTIVE (--draft-model).");
        }
    }

    if no_speculation {
        runtime.draft_engine = None;
        runtime.prompt_lookup = None;
        runtime.draft_model = None;
    } else if let Some(resolved_dir) = resolved_dflash_dir {
        if let Err(err) = runtime.enable_dflash2_draft(&shader_dir, &resolved_dir, ctx_tokens) {
            eprintln!("Vyom: failed to load --dflash-draft: {err}");
            std::process::exit(1);
        }
    }

    if let Some(dflash) = runtime.dflash_drafter.as_ref() {
        println!(
            "Vyom: DFlash 2 block-diffusion speculation ACTIVE (--dflash-draft, block_size={}, sliding_window={}).",
            dflash.config.dflash_config.block_size,
            dflash.config.effective_sliding_window(),
        );
    } else if runtime.draft_engine.is_some() {
        println!("Vyom: Speculative decoding ACTIVE with EAGLE draft head.");
    } else if runtime.prompt_lookup.is_some() {
        println!(
            "Vyom: Prompt-lookup speculative decoding ACTIVE (O(1) n-gram index, 0 MB extra VRAM)."
        );
    } else if runtime.draft_model.is_some() {
        println!("Vyom: Speculative decoding ACTIVE with external --draft-model.");
    } else {
        println!(
            "Vyom: Speculative decoding INACTIVE (standard single-token autoregressive decode). Pass --draft-weights to enable EAGLE."
        );
    }

    let has_prompt = args.iter().any(|arg| arg == "--prompt");
    let has_bench_only = args.iter().any(|arg| arg == "--bench-only");
    let has_bench = args.iter().any(|arg| arg == "--bench");

    let benchmark_report = if (has_bench_only || has_bench)
        && !args.iter().any(|arg| arg == "--skip-startup-benchmark")
        && !has_prompt
    {
        Some(runtime.run_hardware_benchmark().await)
    } else {
        None
    };

    if args.iter().any(|arg| arg == "--chat") {
        use std::io::{BufRead, Write};
        println!("Vyom Interactive Chat REPL (type /exit to quit)");
        let stdin = std::io::stdin();
        loop {
            print!("\nYou> ");
            let _ = std::io::stdout().flush();
            let mut line = String::new();
            if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "/exit" || trimmed == "/quit" {
                break;
            }
            runtime.run_direct_generation(trimmed, 256, 0.0, 0.95).await;
        }
        return;
    }

    if let Some(prompt_str) = args
        .windows(2)
        .find(|window| window[0] == "--prompt")
        .map(|window| window[1].clone())
    {
        let max_tokens = args
            .windows(2)
            .find(|w| w[0] == "--max-tokens")
            .and_then(|w| w[1].parse::<usize>().ok())
            .unwrap_or(32);
        let temp = args
            .windows(2)
            .find(|w| w[0] == "--temp" || w[0] == "--temperature")
            .and_then(|w| w[1].parse::<f32>().ok())
            .unwrap_or(0.0);
        let top_p = args
            .windows(2)
            .find(|w| w[0] == "--top-p")
            .and_then(|w| w[1].parse::<f32>().ok())
            .unwrap_or(0.95);

        runtime
            .run_direct_generation(&prompt_str, max_tokens, temp, top_p)
            .await;
        return;
    }

    if let Some(report_path) = args
        .windows(2)
        .find(|window| window[0] == "--benchmark-json")
        .map(|window| PathBuf::from(&window[1]))
    {
        let Some(report) = benchmark_report.as_ref() else {
            eprintln!(
                "--benchmark-json requires the startup benchmark; remove --skip-startup-benchmark"
            );
            std::process::exit(2);
        };
        let report_bytes = serde_json::to_vec_pretty(report).unwrap_or_else(|err| {
            eprintln!("Could not serialize benchmark report: {err}");
            std::process::exit(1);
        });
        if let Err(err) = std::fs::write(&report_path, report_bytes) {
            eprintln!(
                "Could not write benchmark report {}: {err}",
                report_path.display()
            );
            std::process::exit(1);
        }
        println!("Vyom benchmark report written to {}", report_path.display());
    }

    if args.iter().any(|a| a == "--bench-only") {
        return;
    }

    let metrics = Arc::new(ServerMetrics::default());
    metrics.set_memory_budget(
        budget_plan.model_weight_bytes,
        budget_plan.draft_weight_bytes,
        budget_plan.scratch_bytes,
        budget_plan.kv_pool_bytes,
        budget_plan.effective_budget_bytes,
        kv_quant_int8,
    );
    runtime.attach_metrics(metrics.clone());

    let tokenizer = runtime.tokenizer.clone();
    let (work_tx, work_rx) = mpsc::unbounded_channel();

    tokio::spawn(async move {
        orca_batch_worker_loop(runtime, work_rx).await;
    });

    let host = args
        .windows(2)
        .find(|w| w[0] == "--host")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let port = args
        .windows(2)
        .find(|w| w[0] == "--port")
        .and_then(|w| w[1].parse::<u16>().ok())
        .unwrap_or(8080);

    if host == "0.0.0.0" {
        eprintln!(
            "WARNING: Binding to 0.0.0.0 exposes Vyom to network interfaces without authentication. Default 127.0.0.1 is recommended for local deployments."
        );
    }

    let bind_addr = format!("{host}:{port}");

    let handle = ServerHandle {
        work_tx,
        tokenizer,
        model_name: desc.model_name.clone(),
        metrics,
        max_prompt_tokens: ctx_tokens as usize,
        max_completion_tokens: 4096,
        max_concurrent_requests: 128,
    };

    let app = create_app(handle);

    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .unwrap_or_else(|err| {
            eprintln!("Failed to bind server to {bind_addr}: {err}");
            std::process::exit(1);
        });
    println!(
        "Vyom Production Server (ORCA continuous batching) listening on http://{}",
        bind_addr
    );
    let shutdown_signal = async {
        let _ = tokio::signal::ctrl_c().await;
        println!("\nVyom server received termination signal; shutting down gracefully...");
    };
    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal)
        .await
    {
        eprintln!("Error: server failed: {err}");
        std::process::exit(1);
    }
    println!("Vyom server stopped successfully.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_display_model_name_hub_and_local() {
        assert_eq!(
            resolve_display_model_name("mlx-community/Qwen2.5-3B-Instruct-4bit", true),
            Some("mlx-community/Qwen2.5-3B-Instruct-4bit".to_string())
        );
        assert_eq!(
            resolve_display_model_name("/path/to/Qwen2.5-3B-Instruct-4bit", false),
            Some("Qwen2.5-3B-Instruct-4bit".to_string())
        );
        assert_eq!(
            resolve_display_model_name("/path/to/Qwen2.5-3B-Instruct-4bit/", false),
            Some("Qwen2.5-3B-Instruct-4bit".to_string())
        );
        assert_eq!(
            resolve_display_model_name("relative/Spark-X2.5-4B", false),
            Some("Spark-X2.5-4B".to_string())
        );
        assert_eq!(resolve_display_model_name("   ", true), None);
    }

    #[test]
    fn test_looks_like_local_path() {
        assert!(looks_like_local_path("/tmp/missing-model"));
        assert!(looks_like_local_path("./missing-model"));
        assert!(looks_like_local_path("../missing-model"));
        assert!(looks_like_local_path("~/models/foo"));
        assert!(!looks_like_local_path(
            "mlx-community/Qwen2.5-3B-Instruct-4bit"
        ));
    }
}
