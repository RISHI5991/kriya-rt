//! Content-Addressed Persistent SSD Radix Prefix Cache.
//!
//! Persists full KV-cache blocks (16 tokens/block) across process restarts with:
//! - Deterministic 64-bit FNV-1a + SplitMix64 rolling prefix hashes
//! - SHA-256 `model_cache_key` isolation across architectures, checkpoints, block sizes, and BF16 vs INT8 KV
//! - Atomic `write tmp -> rename` binary records with 8-byte SHA-256 integrity checks (fail-closed)
//! - Oldest-mtime LRU disk cap enforcement (`--max-cache-disk`, `0` disables) scanning only finalized `*.vyomkv` files

use ring::digest::{Context, SHA256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;
use thiserror::Error;
use vyom_core::descriptor::{
    AttentionMaskVariant, ChannelMixerDescriptor, ModelArchDescriptor, PositionalEncoding,
    SequenceMixerDescriptor,
};

const CACHE_MAGIC: &[u8; 8] = b"VYOMKV01";
const CACHE_VERSION: u32 = 1;
const HEADER_LEN: usize = 36; // 8(magic) + 4(ver) + 8(hash) + 4(blk_sz) + 4(payload_len) + 8(sha256_prefix)
const CACHE_EXT: &str = "vyomkv";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns the default persistent KV cache directory (`~/.cache/vyom/kv_cache`).
pub fn default_ssd_cache_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".cache")
            .join("vyom")
            .join("kv_cache")
    } else {
        std::env::temp_dir().join("vyom").join("kv_cache")
    }
}

/// Expands a leading `~/` prefix against `$HOME`.
pub fn expand_cache_path(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    if raw == "~"
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home);
    }
    PathBuf::from(raw)
}

#[derive(Error, Debug)]
pub enum SsdCacheError {
    #[error("SSD cache I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid SSD cache configuration: {0}")]
    InvalidConfig(String),
}

/// SplitMix64 finalizer for strong 64-bit avalanche per prefix block boundary.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Computes deterministic 64-bit rolling FNV-1a + SplitMix64 prefix hashes for every
/// full block `tokens[0..(blk_idx + 1) * block_size]`.
pub fn compute_prefix_hashes(tokens: &[u32], block_size: usize) -> Vec<u64> {
    if block_size == 0 || tokens.len() < block_size {
        return Vec::new();
    }
    let num_blocks = tokens.len() / block_size;
    let mut out = Vec::with_capacity(num_blocks);
    let mut state: u64 = 0xcbf2_9ce4_8422_2325;
    for b in (block_size as u64).to_le_bytes() {
        state ^= b as u64;
        state = state.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for chunk in tokens.chunks_exact(block_size) {
        for &tok in chunk {
            for b in tok.to_le_bytes() {
                state ^= b as u64;
                state = state.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        state = splitmix64(state);
        out.push(state);
    }
    out
}

fn feed_framed_bytes(ctx: &mut Context, bytes: &[u8]) {
    ctx.update(&(bytes.len() as u64).to_le_bytes());
    ctx.update(bytes);
}

/// Computes a collision-resistant SHA-256 subdirectory key scoping cache entries by
/// model architecture, per-layer KV geometry, `block_size`, `kv_quant_int8`, and
/// checkpoint `config.json` bytes + shard byte lengths.
pub fn compute_model_cache_key(
    desc: &ModelArchDescriptor,
    block_size: u32,
    kv_quant_int8: bool,
    checkpoint_dir: Option<&Path>,
) -> String {
    let mut ctx = Context::new(&SHA256);
    ctx.update(b"VYOM_SSD_CACHE_KEY_V1");
    feed_framed_bytes(&mut ctx, desc.family.as_bytes());
    feed_framed_bytes(&mut ctx, desc.model_name.as_bytes());
    ctx.update(&desc.hidden_size.to_le_bytes());
    ctx.update(&desc.vocab_size.to_le_bytes());
    ctx.update(&desc.max_position_embeddings.to_le_bytes());
    ctx.update(&[u8::from(desc.tie_word_embeddings)]);
    ctx.update(&[match desc.attn_output_gate {
        None => 0,
        Some(vyom_core::descriptor::AttentionOutputGateMode::Sigmoid) => 1,
        Some(vyom_core::descriptor::AttentionOutputGateMode::SiLU) => 2,
    }]);
    ctx.update(&(desc.layers.len() as u64).to_le_bytes());

    for layer in &desc.layers {
        ctx.update(&layer.layer_idx.to_le_bytes());
        match layer.seq_mixer {
            SequenceMixerDescriptor::GroupedQueryAttention {
                num_q_heads,
                num_kv_heads,
                head_dim,
                pos_encoding,
                mask_variant,
                qk_norm,
                qkv_bias,
                attn_logit_softcap,
                ..
            } => {
                ctx.update(&[1u8]);
                ctx.update(&num_q_heads.to_le_bytes());
                ctx.update(&num_kv_heads.to_le_bytes());
                ctx.update(&head_dim.to_le_bytes());
                ctx.update(&[u8::from(qkv_bias), u8::from(qk_norm.is_some())]);
                ctx.update(&attn_logit_softcap.unwrap_or(0.0).to_bits().to_le_bytes());
                match pos_encoding {
                    PositionalEncoding::RoPE {
                        theta,
                        rotary_dim,
                        interleaved,
                        scaling_factor,
                    } => {
                        ctx.update(&[1u8]);
                        ctx.update(&theta.to_bits().to_le_bytes());
                        ctx.update(&rotary_dim.to_le_bytes());
                        ctx.update(&[u8::from(interleaved)]);
                        ctx.update(&scaling_factor.to_bits().to_le_bytes());
                    }
                    PositionalEncoding::None => ctx.update(&[0u8]),
                }
                match mask_variant {
                    AttentionMaskVariant::Causal => ctx.update(&[0u8]),
                    AttentionMaskVariant::SlidingWindowCausal { window_size } => {
                        ctx.update(&[1u8]);
                        ctx.update(&window_size.to_le_bytes());
                    }
                }
            }
            SequenceMixerDescriptor::GatedDeltaNetRecurrence {
                num_heads,
                head_key_dim,
                head_val_dim,
                short_conv_kernel_size,
            } => {
                ctx.update(&[2u8]);
                ctx.update(&num_heads.to_le_bytes());
                ctx.update(&head_key_dim.to_le_bytes());
                ctx.update(&head_val_dim.to_le_bytes());
                ctx.update(&short_conv_kernel_size.to_le_bytes());
            }
        }
        match layer.channel_mixer {
            ChannelMixerDescriptor::DenseMlp {
                intermediate_size,
                use_bias,
                ..
            } => {
                ctx.update(&[1u8]);
                ctx.update(&intermediate_size.to_le_bytes());
                ctx.update(&[u8::from(use_bias)]);
            }
            ChannelMixerDescriptor::SparseMoE {
                num_total_experts,
                num_active_experts,
                expert_intermediate_size,
                ..
            } => {
                ctx.update(&[2u8]);
                ctx.update(&num_total_experts.to_le_bytes());
                ctx.update(&num_active_experts.to_le_bytes());
                ctx.update(&expert_intermediate_size.to_le_bytes());
            }
        }
    }

    ctx.update(&block_size.to_le_bytes());
    ctx.update(&[u8::from(kv_quant_int8)]);

    if let Some(dir) = checkpoint_dir {
        ctx.update(&[1u8]);
        if let Ok(cfg_bytes) = fs::read(dir.join("config.json")) {
            ctx.update(&[1u8]);
            feed_framed_bytes(&mut ctx, &cfg_bytes);
        } else {
            ctx.update(&[0u8]);
        }

        let mut shard_lengths: Vec<(String, u64)> = Vec::new();
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) == Some("safetensors")
                    && let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && let Ok(meta) = entry.metadata()
                {
                    shard_lengths.push((name.to_string(), meta.len()));
                }
            }
        }
        shard_lengths.sort_by(|a, b| a.0.cmp(&b.0));
        ctx.update(&(shard_lengths.len() as u64).to_le_bytes());
        for (name, len) in shard_lengths {
            feed_framed_bytes(&mut ctx, name.as_bytes());
            ctx.update(&len.to_le_bytes());
        }
    } else {
        ctx.update(&[0u8]);
    }

    let digest = ctx.finish();
    digest.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn compute_record_checksum(body_after_magic_excluding_checksum: &[u8], rest: &[u8]) -> [u8; 8] {
    let mut ctx = Context::new(&SHA256);
    ctx.update(CACHE_MAGIC);
    ctx.update(body_after_magic_excluding_checksum);
    ctx.update(rest);
    let digest = ctx.finish();
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest.as_ref()[..8]);
    out
}

/// Content-addressed persistent SSD prefix cache storing serialized per-block GPU KV states.
#[derive(Debug, Clone)]
pub struct SsdPrefixCache {
    cache_root: PathBuf,
    model_dir: PathBuf,
    model_cache_key: String,
    block_size: u32,
    max_disk_bytes: u64,
}

impl SsdPrefixCache {
    /// Opens (creating directories if needed) a content-addressed SSD prefix cache scoped by
    /// `model_cache_key` inside `cache_root`. Setting `max_disk_bytes = 0` disables persistence.
    pub fn open(
        cache_root: &Path,
        model_cache_key: String,
        block_size: u32,
        max_disk_bytes: u64,
    ) -> Result<Self, SsdCacheError> {
        if block_size == 0 {
            return Err(SsdCacheError::InvalidConfig(
                "block_size must be > 0".into(),
            ));
        }
        if model_cache_key.is_empty() {
            return Err(SsdCacheError::InvalidConfig(
                "model_cache_key cannot be empty".into(),
            ));
        }
        let model_dir = cache_root.join(&model_cache_key);
        if max_disk_bytes > 0 {
            fs::create_dir_all(&model_dir)?;
        }
        Ok(Self {
            cache_root: cache_root.to_path_buf(),
            model_dir,
            model_cache_key,
            block_size,
            max_disk_bytes,
        })
    }

    #[inline]
    pub fn max_disk_bytes(&self) -> u64 {
        self.max_disk_bytes
    }

    #[inline]
    pub fn cache_root(&self) -> &Path {
        &self.cache_root
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_disk_bytes > 0
    }

    #[inline]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    #[inline]
    pub fn model_cache_key(&self) -> &str {
        &self.model_cache_key
    }

    #[inline]
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    #[inline]
    pub fn block_path(&self, prefix_hash: u64) -> PathBuf {
        self.model_dir
            .join(format!("{prefix_hash:016x}.{CACHE_EXT}"))
    }

    #[inline]
    pub fn contains_block(&self, prefix_hash: u64) -> bool {
        self.is_enabled() && self.block_path(prefix_hash).is_file()
    }

    fn touch_mtime(path: &Path) {
        if let Ok(file) = OpenOptions::new().read(true).write(true).open(path) {
            let _ = file.set_modified(SystemTime::now());
        }
    }

    fn collect_finalized_files(dir: &Path, out: &mut Vec<(PathBuf, u64, SystemTime)>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if let Ok(ft) = entry.file_type() {
                if ft.is_dir() {
                    Self::collect_finalized_files(&path, out);
                } else if ft.is_file()
                    && path.extension().and_then(|s| s.to_str()) == Some(CACHE_EXT)
                    && let Ok(meta) = entry.metadata()
                {
                    let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                    out.push((path, meta.len(), mtime));
                }
            }
        }
    }

    /// Computes total byte size of all finalized `*.vyomkv` files under `cache_root`.
    pub fn total_disk_usage_bytes(&self) -> u64 {
        let mut files = Vec::new();
        Self::collect_finalized_files(&self.cache_root, &mut files);
        files.iter().map(|(_, sz, _)| *sz).sum()
    }

    fn enforce_disk_limit(&self, incoming_bytes: u64) -> Result<(), SsdCacheError> {
        if self.max_disk_bytes == 0 {
            return Ok(());
        }
        let mut files = Vec::new();
        Self::collect_finalized_files(&self.cache_root, &mut files);
        let mut total_bytes: u64 = files.iter().map(|(_, sz, _)| *sz).sum();
        if total_bytes.saturating_add(incoming_bytes) <= self.max_disk_bytes {
            return Ok(());
        }
        // Oldest mtime first (tie-break deterministically by path)
        files.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

        for (path, sz, _) in files {
            if total_bytes.saturating_add(incoming_bytes) <= self.max_disk_bytes {
                break;
            }
            match fs::remove_file(&path) {
                Ok(()) => {
                    total_bytes = total_bytes.saturating_sub(sz);
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    total_bytes = total_bytes.saturating_sub(sz);
                }
                Err(_) => {}
            }
        }
        Ok(())
    }

    /// Atomically persists a full KV block (`write tmp -> rename`) under `model_dir`.
    /// Returns `Ok(true)` if written, `Ok(false)` if disabled, oversized, or already cached.
    pub fn save_block(
        &self,
        prefix_hash: u64,
        block_tokens: &[u32],
        kv_payload: &[u8],
    ) -> Result<bool, SsdCacheError> {
        if !self.is_enabled() {
            return Ok(false);
        }
        if block_tokens.len() != self.block_size as usize {
            return Err(SsdCacheError::InvalidConfig(format!(
                "block_tokens len {} != block_size {}",
                block_tokens.len(),
                self.block_size
            )));
        }
        let Ok(payload_len_u32) = u32::try_from(kv_payload.len()) else {
            return Err(SsdCacheError::InvalidConfig(
                "KV payload exceeds u32 length".into(),
            ));
        };

        let target_path = self.block_path(prefix_hash);
        if target_path.is_file() {
            Self::touch_mtime(&target_path);
            return Ok(false);
        }

        let tokens_bytes_len = std::mem::size_of_val(block_tokens);
        let total_len = HEADER_LEN + tokens_bytes_len + kv_payload.len();
        if (total_len as u64) > self.max_disk_bytes {
            return Ok(false);
        }

        fs::create_dir_all(&self.model_dir)?;
        self.enforce_disk_limit(total_len as u64)?;

        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(CACHE_MAGIC);
        buf.extend_from_slice(&CACHE_VERSION.to_le_bytes());
        buf.extend_from_slice(&prefix_hash.to_le_bytes());
        buf.extend_from_slice(&self.block_size.to_le_bytes());
        buf.extend_from_slice(&payload_len_u32.to_le_bytes());
        // Reserve 8-byte checksum slot at [28..36]
        buf.extend_from_slice(&[0u8; 8]);
        for &tok in block_tokens {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        buf.extend_from_slice(kv_payload);

        let checksum = compute_record_checksum(&buf[8..28], &buf[HEADER_LEN..]);
        buf[28..HEADER_LEN].copy_from_slice(&checksum);

        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.model_dir.join(format!(
            ".{prefix_hash:016x}.{}.{seq}.tmp",
            std::process::id()
        ));

        let write_res = (|| -> Result<(), std::io::Error> {
            let mut file = fs::File::create(&tmp_path)?;
            file.write_all(&buf)?;
            file.flush()?;
            fs::rename(&tmp_path, &target_path)?;
            Ok(())
        })();

        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(SsdCacheError::Io(err));
        }

        Ok(true)
    }

    /// Loads and strictly validates a persisted KV block.
    /// Fail-closed: any magic, version, hash, length, checksum, or token mismatch removes
    /// the corrupt file and returns `Ok(None)`.
    pub fn load_block(
        &self,
        prefix_hash: u64,
        expected_block_tokens: &[u32],
        expected_payload_len: usize,
    ) -> Result<Option<Vec<u8>>, SsdCacheError> {
        if !self.is_enabled() || expected_block_tokens.len() != self.block_size as usize {
            return Ok(None);
        }
        let path = self.block_path(prefix_hash);
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(SsdCacheError::Io(err)),
        };

        let tokens_bytes_len = (self.block_size as usize) * std::mem::size_of::<u32>();
        let expected_total_len = HEADER_LEN + tokens_bytes_len + expected_payload_len;
        if bytes.len() != expected_total_len || bytes.len() < HEADER_LEN {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }

        if &bytes[0..8] != CACHE_MAGIC {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let stored_hash = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        let stored_block_size = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let stored_payload_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        let stored_checksum: [u8; 8] = bytes[28..HEADER_LEN].try_into().unwrap();

        if version != CACHE_VERSION
            || stored_hash != prefix_hash
            || stored_block_size != self.block_size
            || stored_payload_len != expected_payload_len
        {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }

        let computed_checksum = compute_record_checksum(&bytes[8..28], &bytes[HEADER_LEN..]);
        if computed_checksum != stored_checksum {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }

        let tokens_end = HEADER_LEN + tokens_bytes_len;
        for (idx, chunk) in bytes[HEADER_LEN..tokens_end].chunks_exact(4).enumerate() {
            let tok = u32::from_le_bytes(chunk.try_into().unwrap());
            if tok != expected_block_tokens[idx] {
                let _ = fs::remove_file(&path);
                return Ok(None);
            }
        }

        Self::touch_mtime(&path);
        Ok(Some(bytes[tokens_end..].to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;
    use vyom_core::descriptor::{
        ActivationVariant, AttentionMaskVariant, ChannelMixerDescriptor, LayerDescriptor,
        NormVariant, PhaseRoutingPolicy,
    };
    use vyom_core::tensor::DType;

    fn test_descriptor(family: &str, num_kv_heads: u32, head_dim: u32) -> ModelArchDescriptor {
        let rms = NormVariant::RmsNorm {
            eps: 1e-6,
            zero_centered_unit_offset: false,
        };
        let layers = (0..2)
            .map(|layer_idx| LayerDescriptor {
                layer_idx,
                attn_norm: rms,
                seq_mixer: SequenceMixerDescriptor::GroupedQueryAttention {
                    num_q_heads: 4,
                    num_kv_heads,
                    head_dim,
                    pos_encoding: PositionalEncoding::RoPE {
                        theta: 10_000.0,
                        rotary_dim: head_dim,
                        interleaved: false,
                        scaling_factor: 1.0,
                    },
                    mask_variant: AttentionMaskVariant::Causal,
                    qk_norm: None,
                    qkv_bias: false,
                    attn_logit_softcap: None,
                    split_k_decode_threshold: 128,
                },
                post_attn_norm: None,
                ffn_norm: rms,
                channel_mixer: ChannelMixerDescriptor::DenseMlp {
                    intermediate_size: 256,
                    activation: ActivationVariant::SwiGLU,
                    use_bias: false,
                },
                post_ffn_norm: None,
            })
            .collect();

        ModelArchDescriptor {
            family: family.into(),
            model_name: format!("test-{family}"),
            vocab_size: 128,
            hidden_size: 256,
            max_position_embeddings: 2048,
            weight_dtype: DType::Q4Group64,
            tie_word_embeddings: true,
            final_norm: rms,
            final_logit_softcap: None,
            attn_output_gate: None,
            phase_policy: PhaseRoutingPolicy::default(),
            layers,
        }
    }

    #[test]
    fn test_rolling_prefix_hashes_determinism_and_sensitivity() {
        let p1: Vec<u32> = (1..=48).collect();
        let mut p2 = p1.clone();
        p2[17] = 9999; // differs in block 1

        let h1 = compute_prefix_hashes(&p1, 16);
        let h1_again = compute_prefix_hashes(&p1, 16);
        let h2 = compute_prefix_hashes(&p2, 16);

        assert_eq!(h1.len(), 3);
        assert_eq!(h1, h1_again);
        assert_eq!(h1[0], h2[0], "shared block 0 must match");
        assert_ne!(h1[1], h2[1], "diverging block 1 must differ");
        assert_ne!(
            h1[2], h2[2],
            "identical block 2 tokens after differing prefix must still differ"
        );
    }

    #[test]
    fn test_model_cache_key_isolation() {
        let tmp = TempDir::new().unwrap();
        let dir_a = tmp.path().join("ckpt_a");
        let dir_b = tmp.path().join("ckpt_b");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        fs::write(dir_a.join("config.json"), b"{\"model_type\":\"qwen2\"}").unwrap();
        fs::write(dir_a.join("model.safetensors"), vec![0u8; 1024]).unwrap();
        fs::write(dir_b.join("config.json"), b"{\"model_type\":\"qwen2\"}").unwrap();
        fs::write(dir_b.join("model.safetensors"), vec![0u8; 2048]).unwrap();

        let desc_a = test_descriptor("qwen2", 2, 128);
        let desc_b = test_descriptor("spark2_5", 4, 256);

        let k_bf16 = compute_model_cache_key(&desc_a, 16, false, Some(&dir_a));
        let k_int8 = compute_model_cache_key(&desc_a, 16, true, Some(&dir_a));
        let k_blk32 = compute_model_cache_key(&desc_a, 32, false, Some(&dir_a));
        let k_diff_ckpt = compute_model_cache_key(&desc_a, 16, false, Some(&dir_b));
        let k_diff_arch = compute_model_cache_key(&desc_b, 16, false, Some(&dir_a));

        assert_ne!(k_bf16, k_int8, "BF16 and INT8 KV must never collide");
        assert_ne!(k_bf16, k_blk32, "different block sizes must never collide");
        assert_ne!(
            k_bf16, k_diff_ckpt,
            "different checkpoint lengths must never collide"
        );
        assert_ne!(k_bf16, k_diff_arch, "different models must never collide");
    }

    #[test]
    fn test_ssd_cache_roundtrip_and_corrupt_rejection() {
        let tmp = TempDir::new().unwrap();
        let desc = test_descriptor("qwen2", 2, 128);
        let key = compute_model_cache_key(&desc, 16, false, None);
        let cache = SsdPrefixCache::open(tmp.path(), key, 16, 1024 * 1024).unwrap();

        let tokens: Vec<u32> = (10..26).collect();
        let hash = compute_prefix_hashes(&tokens, 16)[0];
        let payload: Vec<u8> = (0..128).map(|i| (i * 7) as u8).collect();

        assert!(cache.save_block(hash, &tokens, &payload).unwrap());
        let loaded = cache.load_block(hash, &tokens, payload.len()).unwrap();
        assert_eq!(loaded.as_deref(), Some(payload.as_slice()));

        // Token mismatch must reject and delete file
        let mut wrong_tokens = tokens.clone();
        wrong_tokens[0] = 999;
        assert_eq!(
            cache
                .load_block(hash, &wrong_tokens, payload.len())
                .unwrap(),
            None
        );
        assert!(!cache.block_path(hash).exists());

        // Corrupt payload bit-flip must reject and delete file
        assert!(cache.save_block(hash, &tokens, &payload).unwrap());
        let path = cache.block_path(hash);
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x55;
        fs::write(&path, &raw).unwrap();
        assert_eq!(
            cache.load_block(hash, &tokens, payload.len()).unwrap(),
            None
        );
        assert!(!path.exists());

        // Truncated file must reject and delete file
        assert!(cache.save_block(hash, &tokens, &payload).unwrap());
        let raw = fs::read(&path).unwrap();
        fs::write(&path, &raw[..raw.len() - 5]).unwrap();
        assert_eq!(
            cache.load_block(hash, &tokens, payload.len()).unwrap(),
            None
        );
        assert!(!path.exists());

        // Bad magic must reject and delete file
        assert!(cache.save_block(hash, &tokens, &payload).unwrap());
        let mut raw = fs::read(&path).unwrap();
        raw[0] = b'X';
        fs::write(&path, &raw).unwrap();
        assert_eq!(
            cache.load_block(hash, &tokens, payload.len()).unwrap(),
            None
        );
        assert!(!path.exists());
    }

    #[test]
    fn test_ssd_cache_disk_cap_lru_eviction_preserves_tmp_files() {
        let tmp = TempDir::new().unwrap();
        let desc = test_descriptor("qwen2", 2, 64);
        let key = compute_model_cache_key(&desc, 4, false, None);

        // Each record = 36 header + 16 token bytes + 200 payload bytes = 252 bytes.
        // Cap = 520 bytes -> at most 2 records fit simultaneously.
        let cache = SsdPrefixCache::open(tmp.path(), key, 4, 520).unwrap();
        let payload = vec![42u8; 200];

        let t1 = vec![1, 2, 3, 4];
        let t2 = vec![5, 6, 7, 8];
        let t3 = vec![9, 10, 11, 12];
        let h1 = compute_prefix_hashes(&t1, 4)[0];
        let h2 = compute_prefix_hashes(&t2, 4)[0];
        let h3 = compute_prefix_hashes(&t3, 4)[0];

        // Put an unrelated in-flight .tmp file in model_dir and verify eviction never deletes it.
        let inflight_tmp = cache.model_dir().join(".inflight.123.tmp");
        fs::write(&inflight_tmp, vec![1u8; 64]).unwrap();

        assert!(cache.save_block(h1, &t1, &payload).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert!(cache.save_block(h2, &t2, &payload).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(15));

        // Touch h1 via load_block so h2 becomes the oldest LRU entry
        assert_eq!(
            cache.load_block(h1, &t1, payload.len()).unwrap().as_deref(),
            Some(payload.as_slice())
        );
        std::thread::sleep(std::time::Duration::from_millis(15));

        // Saving h3 must evict h2 (oldest), retain h1 (recently accessed), and never touch .tmp
        assert!(cache.save_block(h3, &t3, &payload).unwrap());
        assert!(cache.total_disk_usage_bytes() <= 520);
        assert!(cache.contains_block(h1), "recently accessed h1 must stay");
        assert!(!cache.contains_block(h2), "oldest h2 must be LRU-evicted");
        assert!(cache.contains_block(h3), "newly written h3 must exist");
        assert!(
            inflight_tmp.exists(),
            "in-flight .tmp must never be deleted"
        );

        // Zero cap disables persistence cleanly
        let disabled = SsdPrefixCache::open(tmp.path(), "disabled".into(), 4, 0).unwrap();
        assert!(!disabled.save_block(h1, &t1, &payload).unwrap());
        assert_eq!(disabled.load_block(h1, &t1, payload.len()).unwrap(), None);
    }
}
