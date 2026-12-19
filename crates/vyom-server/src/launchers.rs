//! One-command coding-agent launchers with zero extra HTTP dependencies.
//!
//! Uses `std::net::TcpStream` with a 2-second timeout to probe `/v1/models` on a
//! running Vyom server, then exports the matching OpenAI/Anthropic environment
//! variables and spawns the target coding-agent CLI (or prints env vars with
//! `--print-env` / `--dry-run`).

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::process::{Command, Stdio};
use std::time::Duration;

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_PROBE_RESPONSE_BYTES: usize = 1024 * 1024;
const LOCAL_API_KEY: &str = "vyom-local";

/// Supported coding-agent CLI launchers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentKind {
    Claude,
    Opencode,
    Codex,
    Hermes,
}

impl AgentKind {
    pub const fn binary_name(self) -> &'static str {
        match self {
            AgentKind::Claude => "claude",
            AgentKind::Opencode => "opencode",
            AgentKind::Codex => "codex",
            AgentKind::Hermes => "hermes",
        }
    }

    pub const fn install_hint(self) -> &'static str {
        match self {
            AgentKind::Claude => "npm install -g @anthropic-ai/claude-code",
            AgentKind::Opencode => "curl -fsSL https://opencode.ai/install | bash",
            AgentKind::Codex => "npm install -g @openai/codex",
            AgentKind::Hermes => "Ensure `hermes` is installed and available on your PATH",
        }
    }
}

/// Parsed flags for launcher subcommands (`vyom <agent> [flags] [-- <extra...>]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LauncherArgs {
    pub host: String,
    pub port: u16,
    pub model: Option<String>,
    pub print_env: bool,
    pub extra_args: Vec<String>,
}

/// Resolved environment variables and command line for launching an agent CLI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchSpec {
    pub binary: &'static str,
    pub env: Vec<(&'static str, String)>,
    pub args: Vec<String>,
}

fn format_base_url(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.contains(':') && !trimmed.starts_with('[') && !trimmed.ends_with(']') {
        format!("http://[{trimmed}]:{port}")
    } else {
        format!("http://{trimmed}:{port}")
    }
}

fn format_host_header(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.contains(':') && !trimmed.starts_with('[') && !trimmed.ends_with(']') {
        format!("[{trimmed}]:{port}")
    } else {
        format!("{trimmed}:{port}")
    }
}

fn server_not_found_msg(host: &str, port: u16) -> String {
    let url = format_base_url(host, port);
    format!(
        "No running Vyom server found on {url} — start one with: vyom serve --model <path_or_hf_repo>"
    )
}

/// Prints usage help for a launcher subcommand.
pub fn print_launcher_help(kind: AgentKind) {
    let bin = kind.binary_name();
    println!("Launch {bin} connected to a running Vyom server\n");
    println!(
        "Usage: vyom {bin} [--host <addr>] [--port <port>] [--model <name>] [--print-env | --dry-run] [-- <extra args...>]\n"
    );
    println!("Options:");
    println!("  --host <addr>      Vyom server host (default: 127.0.0.1)");
    println!("  --port <port>      Vyom server port (default: 8080)");
    println!("  --model <name>     Override model ID (skips /v1/models auto-detection)");
    println!("  --print-env        Print KEY=VALUE env vars and command, then exit 0");
    println!("  --dry-run          Alias for --print-env");
    println!("  --help, -h         Print this help message and exit");
}

/// Parses launcher flags. Returns `Ok(None)` when `--help` / `-h` was requested.
pub fn parse_launcher_args(args: &[String]) -> Result<Option<LauncherArgs>, String> {
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model: Option<String> = None;
    let mut print_env = false;
    let mut extra_args = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "--" => {
                extra_args.extend(args[i + 1..].iter().cloned());
                break;
            }
            "--help" | "-h" => return Ok(None),
            "--print-env" | "--dry-run" => {
                print_env = true;
                i += 1;
            }
            "--host" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--host requires a value".to_string())?;
                host = val.clone();
                i += 2;
            }
            "--port" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--port requires a value".to_string())?;
                port = val
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port '{val}' (expected 1..=65535)"))?;
                if port == 0 {
                    return Err("invalid --port '0' (expected 1..=65535)".to_string());
                }
                i += 2;
            }
            "--model" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--model requires a value".to_string())?;
                if val.is_empty() {
                    return Err("--model must not be empty".to_string());
                }
                model = Some(val.clone());
                i += 2;
            }
            other => {
                return Err(format!(
                    "unknown argument '{other}' (pass tool-specific args after '--')"
                ));
            }
        }
    }

    Ok(Some(LauncherArgs {
        host,
        port,
        model,
        print_env,
        extra_args,
    }))
}

/// Decodes an HTTP/1.1 `Transfer-Encoding: chunked` body.
fn decode_chunked_body(mut raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let Some(crlf_pos) = raw.windows(2).position(|w| w == b"\r\n") else {
            return Err("malformed chunked HTTP response (missing size CRLF)".to_string());
        };
        let size_line = std::str::from_utf8(&raw[..crlf_pos])
            .map_err(|_| "malformed chunked HTTP size line".to_string())?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len =
            usize::from_str_radix(hex, 16).map_err(|_| format!("invalid chunk size '{hex}'"))?;
        raw = &raw[crlf_pos + 2..];
        if chunk_len == 0 {
            break;
        }
        if raw.len() < chunk_len + 2 {
            return Err("truncated chunked HTTP response body".to_string());
        }
        out.extend_from_slice(&raw[..chunk_len]);
        raw = &raw[chunk_len + 2..];
    }
    Ok(out)
}

fn parse_models_http_response(resp: &[u8]) -> Result<String, String> {
    let Some(header_end) = resp.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("invalid HTTP response (missing header terminator)".to_string());
    };
    let header_str = std::str::from_utf8(&resp[..header_end])
        .map_err(|_| "invalid HTTP response headers (non-UTF-8)".to_string())?;
    let mut lines = header_str.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status_ok = status_line
        .split_whitespace()
        .nth(1)
        .is_some_and(|code| code == "200");
    if !status_ok {
        return Err(format!("unexpected HTTP status '{status_line}'"));
    }

    let is_chunked = lines.any(|line| {
        if let Some((k, v)) = line.split_once(':') {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        } else {
            false
        }
    });

    let body_raw = &resp[header_end + 4..];
    let body = if is_chunked {
        decode_chunked_body(body_raw)?
    } else {
        body_raw.to_vec()
    };

    let json: serde_json::Value =
        serde_json::from_slice(&body).map_err(|e| format!("invalid JSON from /v1/models: {e}"))?;
    let id = json
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|arr| arr.first())
        .and_then(|item| item.get("id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing data[0].id in /v1/models response".to_string())?;
    Ok(id.to_string())
}

/// Probes `http://<host>:<port>/v1/models` with a 2-second timeout and returns `data[0].id`.
pub fn probe_running_model(host: &str, port: u16) -> Result<String, String> {
    let not_found = || server_not_found_msg(host, port);
    let dial_host = host.trim().trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<_> = (dial_host, port)
        .to_socket_addrs()
        .map_err(|_| not_found())?
        .collect();
    if addrs.is_empty() {
        return Err(not_found());
    }

    let mut stream_opt = None;
    for addr in addrs {
        if let Ok(s) = TcpStream::connect_timeout(&addr, PROBE_TIMEOUT) {
            stream_opt = Some(s);
            break;
        }
    }
    let mut stream = stream_opt.ok_or_else(not_found)?;
    let _ = stream.set_read_timeout(Some(PROBE_TIMEOUT));
    let _ = stream.set_write_timeout(Some(PROBE_TIMEOUT));

    let host_header = format_host_header(host, port);
    let req = format!(
        "GET /v1/models HTTP/1.1\r\nHost: {host_header}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).map_err(|_| not_found())?;

    let mut resp = Vec::with_capacity(1024);
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if resp.len().saturating_add(n) > MAX_PROBE_RESPONSE_BYTES {
                    return Err(not_found());
                }
                resp.extend_from_slice(&buf[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(not_found()),
        }
    }

    parse_models_http_response(&resp).map_err(|_| not_found())
}

fn has_model_flag(args: &[String]) -> bool {
    args.iter()
        .any(|a| a == "--model" || a == "-m" || a.starts_with("--model="))
}

/// Builds the exact environment variables and argument list for the given coding agent.
pub fn build_launch_spec(
    kind: AgentKind,
    host: &str,
    port: u16,
    model: &str,
    extra_args: &[String],
) -> LaunchSpec {
    let base_url = format_base_url(host, port);
    let mut args = Vec::with_capacity(extra_args.len() + 2);
    let env = match kind {
        AgentKind::Claude => {
            args.extend(extra_args.iter().cloned());
            vec![
                ("ANTHROPIC_BASE_URL", base_url),
                ("ANTHROPIC_AUTH_TOKEN", LOCAL_API_KEY.to_string()),
                ("ANTHROPIC_API_KEY", LOCAL_API_KEY.to_string()),
                ("ANTHROPIC_MODEL", model.to_string()),
                ("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1".to_string()),
            ]
        }
        AgentKind::Opencode | AgentKind::Codex | AgentKind::Hermes => {
            if kind == AgentKind::Codex && !has_model_flag(extra_args) {
                args.push("--model".to_string());
                args.push(model.to_string());
            }
            args.extend(extra_args.iter().cloned());
            vec![
                ("OPENAI_BASE_URL", format!("{base_url}/v1")),
                ("OPENAI_API_KEY", LOCAL_API_KEY.to_string()),
                ("OPENAI_MODEL", model.to_string()),
                ("ANTHROPIC_BASE_URL", base_url),
                ("ANTHROPIC_API_KEY", LOCAL_API_KEY.to_string()),
            ]
        }
    };

    LaunchSpec {
        binary: kind.binary_name(),
        env,
        args,
    }
}

fn format_command_preview(spec: &LaunchSpec) -> String {
    let mut parts = Vec::with_capacity(spec.args.len() + 1);
    parts.push(spec.binary.to_string());
    for arg in &spec.args {
        if arg.contains(char::is_whitespace) || arg.contains('"') || arg.contains('\'') {
            parts.push(format!("{arg:?}"));
        } else {
            parts.push(arg.clone());
        }
    }
    parts.join(" ")
}

/// Entrypoint executed from `main.rs` for `vyom claude|opencode|codex|hermes`.
pub fn run_launcher(kind: AgentKind, args: &[String]) -> i32 {
    let parsed = match parse_launcher_args(args) {
        Ok(Some(p)) => p,
        Ok(None) => {
            print_launcher_help(kind);
            return 0;
        }
        Err(err) => {
            eprintln!("Vyom {}: {err}", kind.binary_name());
            return 2;
        }
    };

    let model = match parsed.model {
        Some(m) => m,
        None => match probe_running_model(&parsed.host, parsed.port) {
            Ok(id) => id,
            Err(err) => {
                eprintln!("{err}");
                return 1;
            }
        },
    };

    let spec = build_launch_spec(kind, &parsed.host, parsed.port, &model, &parsed.extra_args);

    if parsed.print_env {
        for (k, v) in &spec.env {
            println!("{k}={v}");
        }
        println!("Command: {}", format_command_preview(&spec));
        return 0;
    }

    let mut cmd = Command::new(spec.binary);
    cmd.args(&spec.args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }

    match cmd.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "Vyom: '{}' binary not found on PATH. Install it with:\n  {}",
                spec.binary,
                kind.install_hint()
            );
            1
        }
        Err(err) => {
            eprintln!("Vyom: failed to launch '{}': {err}", spec.binary);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_models_response_plain_and_chunked() {
        let plain = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"object\":\"list\",\"data\":[{\"id\":\"qwen2.5-3b\"}]}";
        assert_eq!(parse_models_http_response(plain).unwrap(), "qwen2.5-3b");

        let body = b"{\"object\":\"list\",\"data\":[{\"id\":\"spark-4b\"}]}";
        let chunked = format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            body.len(),
            std::str::from_utf8(body).unwrap()
        );
        assert_eq!(
            parse_models_http_response(chunked.as_bytes()).unwrap(),
            "spark-4b"
        );
    }

    #[test]
    fn test_codex_injects_model_unless_present() {
        let s1 = build_launch_spec(AgentKind::Codex, "127.0.0.1", 8080, "m1", &[]);
        assert_eq!(s1.args, vec!["--model", "m1"]);

        let extra = vec!["--model".to_string(), "override".to_string()];
        let s2 = build_launch_spec(AgentKind::Codex, "127.0.0.1", 8080, "m1", &extra);
        assert_eq!(s2.args, extra);
    }
}
