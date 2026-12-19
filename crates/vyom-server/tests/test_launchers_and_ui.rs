//! Integration tests for Step 6C:
//! - Embedded zero-dependency dashboard (`GET /`)
//! - Live telemetry endpoint (`GET /v1/telemetry`)
//! - One-command coding-agent launchers (`claude`, `opencode`, `codex`, `hermes`)
//! - Subcommand `--help` and `serve` backward compatibility

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use serde_json::Value;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tokio::sync::mpsc;
use tower::ServiceExt;
use vyom_server::server::admission::{ServerHandle, SimpleMockTokenizer};
use vyom_server::server::{ServerMetrics, create_app};

fn make_test_handle(model_name: &str, metrics: Arc<ServerMetrics>) -> ServerHandle {
    let (work_tx, _work_rx) = mpsc::unbounded_channel();
    ServerHandle {
        work_tx,
        tokenizer: Arc::new(SimpleMockTokenizer::new(2)),
        model_name: model_name.to_string(),
        metrics,
        max_prompt_tokens: 4096,
        max_completion_tokens: 2048,
        max_concurrent_requests: 64,
    }
}

#[tokio::test]
async fn test_dashboard_html_served_self_contained_and_under_budget() {
    let app = create_app(make_test_handle(
        "qwen2.5-3b-instruct",
        Arc::new(ServerMetrics::default()),
    ));
    let res = app
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let ct = res
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/html"), "unexpected content-type: {ct}");

    let body_bytes = axum::body::to_bytes(res.into_body(), 1024 * 1024)
        .await
        .unwrap();
    assert!(
        body_bytes.len() < 35 * 1024,
        "dashboard.html must be strictly < 35 KB, got {} bytes",
        body_bytes.len()
    );

    let html = std::str::from_utf8(&body_bytes).expect("dashboard.html must be valid UTF-8");
    assert!(html.contains("Vyom"), "dashboard must mention Vyom");
    assert!(
        html.contains("/v1/telemetry"),
        "dashboard must poll /v1/telemetry"
    );
    assert!(
        html.contains("/v1/chat/completions"),
        "dashboard must call /v1/chat/completions"
    );
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "dashboard must contain zero external http:// or https:// URLs"
    );
}

#[tokio::test]
async fn test_telemetry_endpoint_returns_expected_json_and_values() {
    let metrics = Arc::new(ServerMetrics::default());
    metrics.active_requests.store(2, Ordering::Relaxed);
    metrics.total_requests.store(15, Ordering::Relaxed);
    metrics.total_prompt_tokens.store(1200, Ordering::Relaxed);
    metrics.total_tokens_emitted.store(480, Ordering::Relaxed);
    metrics
        .radix_prefix_hits_tokens
        .store(900, Ordering::Relaxed);
    metrics
        .radix_prefix_total_prompt_tokens
        .store(1200, Ordering::Relaxed);
    metrics.ssd_cache_hit_blocks.store(12, Ordering::Relaxed);
    metrics.record_decode_tok_s(42.5);
    metrics.record_ttft_ms(123.4);
    metrics.record_spec_stats(0.75, 2.5);
    metrics.set_memory_budget(
        1_800_000_000,
        200_000_000,
        300_000_000,
        400_000_000,
        6_000_000_000,
        true,
    );

    let app = create_app(make_test_handle("spark-x2.5-4b", metrics.clone()));
    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/telemetry")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let bytes = axum::body::to_bytes(res.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();

    let required_keys = [
        "engine",
        "version",
        "model",
        "uptime_seconds",
        "active_requests",
        "total_requests",
        "prompt_tokens_total",
        "completion_tokens_total",
        "decode_tok_s",
        "ttft_ms",
        "radix_cache_hit_ratio",
        "radix_cache_hit_tokens",
        "ssd_cache_hit_blocks",
        "spec_acceptance_rate",
        "spec_mean_tokens_per_step",
        "memory_weights_bytes",
        "memory_draft_bytes",
        "memory_scratch_bytes",
        "memory_kv_bytes",
        "memory_total_bytes",
        "memory_working_set_bytes",
        "kv_format",
    ];
    for key in required_keys {
        assert!(v.get(key).is_some(), "missing telemetry key '{key}'");
    }

    assert_eq!(v["engine"], "Vyom");
    assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(v["model"], "spark-x2.5-4b");
    assert_eq!(v["active_requests"], 2);
    assert_eq!(v["total_requests"], 15);
    assert_eq!(v["prompt_tokens_total"], 1200);
    assert_eq!(v["completion_tokens_total"], 480);
    assert!((v["decode_tok_s"].as_f64().unwrap() - 42.5).abs() < 1e-6);
    assert!((v["ttft_ms"].as_f64().unwrap() - 123.4).abs() < 1e-6);
    assert!((v["radix_cache_hit_ratio"].as_f64().unwrap() - 0.75).abs() < 1e-6);
    assert_eq!(v["radix_cache_hit_tokens"], 900);
    assert_eq!(v["ssd_cache_hit_blocks"], 12);
    assert!((v["spec_acceptance_rate"].as_f64().unwrap() - 0.75).abs() < 1e-6);
    assert!((v["spec_mean_tokens_per_step"].as_f64().unwrap() - 2.5).abs() < 1e-6);
    assert_eq!(v["memory_weights_bytes"], 1_800_000_000u64);
    assert_eq!(v["memory_draft_bytes"], 200_000_000u64);
    assert_eq!(v["memory_scratch_bytes"], 300_000_000u64);
    assert_eq!(v["memory_kv_bytes"], 400_000_000u64);
    assert_eq!(v["memory_total_bytes"], 2_700_000_000u64);
    assert_eq!(v["memory_working_set_bytes"], 6_000_000_000u64);
    assert_eq!(v["kv_format"], "INT8");

    // Flip to BF16 and confirm kv_format updates.
    metrics.kv_quant_int8.store(false, Ordering::Relaxed);
    let app2 = create_app(make_test_handle("spark-x2.5-4b", metrics));
    let res2 = app2
        .oneshot(
            Request::builder()
                .uri("/v1/telemetry")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let v2: Value = serde_json::from_slice(
        &axum::body::to_bytes(res2.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(v2["kv_format"], "BF16");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_launcher_subcommands_probe_model_and_print_env() {
    let model = "mlx-community/Qwen2.5-3B-Instruct-4bit";
    let app = create_app(make_test_handle(model, Arc::new(ServerMetrics::default())));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    tokio::task::yield_now().await;

    let bin = env!("CARGO_BIN_EXE_vyom").to_string();
    let expected_base = format!("http://127.0.0.1:{port}");
    let expected_openai_base = format!("http://127.0.0.1:{port}/v1");

    let cases = [
        ("claude", "--print-env"),
        ("opencode", "--print-env"),
        ("codex", "--dry-run"),
        ("hermes", "--print-env"),
    ];

    for (subcmd, mode_flag) in cases {
        let bin_cloned = bin.clone();
        let port_str = port.to_string();
        let output = tokio::task::spawn_blocking(move || {
            Command::new(bin_cloned)
                .args([
                    subcmd,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &port_str,
                    mode_flag,
                ])
                .output()
                .expect("failed to execute vyom binary")
        })
        .await
        .unwrap();

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "vyom {subcmd} failed (status={}): stderr={stderr}",
            output.status
        );

        if subcmd == "claude" {
            assert!(stdout.contains(&format!("ANTHROPIC_BASE_URL={expected_base}")));
            assert!(stdout.contains("ANTHROPIC_AUTH_TOKEN=vyom-local"));
            assert!(stdout.contains("ANTHROPIC_API_KEY=vyom-local"));
            assert!(stdout.contains(&format!("ANTHROPIC_MODEL={model}")));
            assert!(stdout.contains("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1"));
            assert!(stdout.contains("Command: claude"));
        } else {
            assert!(stdout.contains(&format!("OPENAI_BASE_URL={expected_openai_base}")));
            assert!(stdout.contains("OPENAI_API_KEY=vyom-local"));
            assert!(stdout.contains(&format!("OPENAI_MODEL={model}")));
            assert!(stdout.contains(&format!("ANTHROPIC_BASE_URL={expected_base}")));
            assert!(stdout.contains("ANTHROPIC_API_KEY=vyom-local"));
            if subcmd == "codex" {
                assert!(
                    stdout.contains(&format!("Command: codex --model {model}")),
                    "expected codex to pass --model, got:\n{stdout}"
                );
            } else {
                assert!(stdout.contains(&format!("Command: {subcmd}")));
            }
        }
    }

    server_task.abort();
}

#[test]
fn test_launcher_unreachable_server_and_explicit_model_override() {
    let bin = env!("CARGO_BIN_EXE_vyom");
    // Grab an unused ephemeral port and immediately drop the listener.
    let dead_port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };

    let output = Command::new(bin)
        .args([
            "claude",
            "--host",
            "127.0.0.1",
            "--port",
            &dead_port.to_string(),
            "--print-env",
        ])
        .output()
        .expect("failed to execute vyom binary");

    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let expected = format!(
        "No running Vyom server found on http://127.0.0.1:{dead_port} — start one with: vyom serve --model <path_or_hf_repo>"
    );
    assert!(
        stderr.contains(&expected),
        "expected stderr to contain '{expected}', got: '{stderr}'"
    );

    // Explicit --model bypasses probe even against unreachable port.
    let override_out = Command::new(bin)
        .args([
            "claude",
            "--host",
            "127.0.0.1",
            "--port",
            &dead_port.to_string(),
            "--model",
            "custom-override",
            "--print-env",
        ])
        .output()
        .expect("failed to execute vyom binary");
    assert!(override_out.status.success());
    let stdout = String::from_utf8_lossy(&override_out.stdout);
    assert!(stdout.contains("ANTHROPIC_MODEL=custom-override"));
}

#[test]
fn test_help_lists_subcommands_and_serve_backward_compat() {
    let bin = env!("CARGO_BIN_EXE_vyom");

    let top = Command::new(bin).arg("--help").output().unwrap();
    assert!(top.status.success());
    let top_out = String::from_utf8_lossy(&top.stdout);
    for cmd in ["serve", "claude", "opencode", "codex", "hermes"] {
        assert!(
            top_out.contains(cmd),
            "missing subcommand '{cmd}' in --help"
        );
    }

    let serve = Command::new(bin)
        .args(["serve", "--help"])
        .output()
        .unwrap();
    assert!(serve.status.success());
    let serve_out = String::from_utf8_lossy(&serve.stdout);
    assert!(serve_out.contains("--model"));
    assert!(serve_out.contains("--kv-quant"));
}

#[test]
fn test_version_and_clean_cli_errors_without_panic() {
    let bin = env!("CARGO_BIN_EXE_vyom");

    let ver = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert_eq!(
        String::from_utf8_lossy(&ver.stdout).trim(),
        format!("vyom {}", env!("CARGO_PKG_VERSION"))
    );

    let missing_local = Command::new(bin)
        .args(["--model", "/nonexistent/vyom-missing-model-dir"])
        .output()
        .unwrap();
    assert_eq!(missing_local.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&missing_local.stderr);
    assert!(
        stderr.starts_with("Error:") && !stderr.contains("panicked"),
        "expected clean Error: exit without panic, got: {stderr}"
    );

    let bad_cfg_dir = tempfile::tempdir().unwrap();
    std::fs::write(bad_cfg_dir.path().join("config.json"), "{not-valid-json").unwrap();
    let bad_cfg = Command::new(bin)
        .args(["--model", bad_cfg_dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(bad_cfg.status.code(), Some(1));
    let bad_stderr = String::from_utf8_lossy(&bad_cfg.stderr);
    assert!(
        bad_stderr.starts_with("Error:")
            && bad_stderr.contains("invalid config.json")
            && !bad_stderr.contains("panicked"),
        "expected clean invalid config.json error without panic, got: {bad_stderr}"
    );
}
