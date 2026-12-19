//! Inference Engine Runtime and ORCA Batching Worker.

use crate::server::admission::{ActiveStreamState, EnqueueRequestCmd};
use crate::server::metrics::{ServerMetrics, current_timestamp_us};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use std::{collections::HashMap, path::Path, sync::Arc};
use tokio::sync::mpsc;
use vyom_core::descriptor::ModelArchDescriptor;
use vyom_core::tokenizer::VyomTokenizer;
use vyom_kv::bsr_paged::{FlashInferSchedulePlan, PagedKvCacheManager};
use vyom_kv::ssd_cache::{
    SsdPrefixCache, compute_model_cache_key, compute_prefix_hashes, default_ssd_cache_dir,
};
use vyom_metal::dflash2::MetalDFlash2Drafter;
use vyom_metal::encoder::{MetalExecutor, SamplingConfig};
use vyom_scheduler::orca_engine::{
    InferenceRequest, InstanceRole, OrcaMachineScheduler, ServiceLevelObjective,
};
use vyom_speculate::eagle_medusa::{DeterministicRng, DraftTreeTopology, EagleDraftEngine};
use vyom_speculate::prompt_lookup::{PromptLookupDrafter, PromptLookupState};

pub struct EngineRuntime {
    pub descriptor: ModelArchDescriptor,
    pub scheduler: OrcaMachineScheduler,
    pub executor: MetalExecutor,
    pub tokenizer: Arc<VyomTokenizer>,
    pub draft_engine: Option<EagleDraftEngine>,
    pub prompt_lookup: Option<PromptLookupDrafter>,
    pub prompt_lookup_states: HashMap<u64, PromptLookupState>,
    pub draft_model: Option<(ModelArchDescriptor, Box<MetalExecutor>, PagedKvCacheManager)>,
    pub dflash_drafter: Option<MetalDFlash2Drafter>,
    pub draft_rng: DeterministicRng,
    pub decode_plan_workspace: FlashInferSchedulePlan,
    pub metrics: Arc<ServerMetrics>,
    pub checkpoint_dir: Option<PathBuf>,
    pub ssd_cache: Option<SsdPrefixCache>,
    pub ssd_cache_hit_blocks: u64,
    last_synced_radix_hits: u64,
    last_synced_radix_total: u64,
    last_synced_ssd_hits: u64,
    req_start_times: HashMap<u64, Instant>,
    pub total_tokens_emitted: usize,
    pub spec_steps: u64,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub spec_decode_steps: u64,
    pub spec_decode_tokens_emitted: u64,
}

/// One reproducible point from the built-in hardware benchmark.
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkSample {
    pub prompt_tokens: usize,
    /// Median Time-To-First-Token across benchmark runs (ms)
    pub ttft_ms: f64,
    /// P50 TTFT across benchmark runs (ms)
    pub ttft_p50_ms: f64,
    /// P95 TTFT across benchmark runs (ms)
    pub ttft_p95_ms: f64,
    /// Prefill tokens per second (based on median TTFT)
    pub prefill_tokens_per_second: f64,
    /// Median Time-Per-Output-Token across benchmark runs (ms)
    pub tpot_ms: f64,
    /// P50 TPOT across benchmark runs (ms)
    pub tpot_p50_ms: f64,
    /// P95 TPOT across benchmark runs (ms)
    pub tpot_p95_ms: f64,
    /// Decode tokens per second (based on median TPOT)
    pub decode_tokens_per_second: f64,
    pub sampled_token_ids: Vec<u32>,
}

/// Computes the p-th percentile from a sorted slice of f64 values.
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (p / 100.0) * (sorted.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = (rank.ceil() as usize).min(sorted.len() - 1);
    let frac = rank - lower as f64;
    sorted[lower] + (sorted[upper] - sorted[lower]) * frac
}

/// Machine-readable evidence for a single Vyom benchmark invocation.
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub schema_version: u32,
    pub engine: &'static str,
    pub model_name: String,
    pub model_family: String,
    pub model_weight_format: &'static str,
    pub model_layers: usize,
    pub speculative_decoding_enabled: bool,
    pub measured_at_unix_s: u64,
    pub samples: Vec<BenchmarkSample>,
}

/// Configuration options for [`EngineRuntime::new_with_options`].
#[derive(Debug, Clone)]
pub struct EngineRuntimeOptions {
    pub num_kv_blocks: u32,
    pub kv_quant_int8: bool,
    pub persistent_cache: bool,
    pub cache_dir: Option<PathBuf>,
    pub max_cache_disk_bytes: u64,
}

impl Default for EngineRuntimeOptions {
    fn default() -> Self {
        Self {
            num_kv_blocks: 8192u32.div_ceil(16),
            kv_quant_int8: false,
            persistent_cache: false,
            cache_dir: None,
            max_cache_disk_bytes: 8 * 1024 * 1024 * 1024,
        }
    }
}

impl EngineRuntime {
    /// Initializes the production runtime with a validated checkpoint and Metal backend.
    pub fn new(
        descriptor: ModelArchDescriptor,
        shader_dir: &Path,
        checkpoint_dir: &Path,
        draft_weights_path: Option<&Path>,
    ) -> Result<Self, String> {
        Self::new_with_ctx(
            descriptor,
            shader_dir,
            checkpoint_dir,
            draft_weights_path,
            8192,
        )
    }

    /// Initializes the production runtime with a configurable KV cache context budget (in tokens).
    pub fn new_with_ctx(
        descriptor: ModelArchDescriptor,
        shader_dir: &Path,
        checkpoint_dir: &Path,
        draft_weights_path: Option<&Path>,
        ctx_tokens: u32,
    ) -> Result<Self, String> {
        let num_kv_blocks = ctx_tokens.div_ceil(16).max(64);
        Self::new_with_options(
            descriptor,
            shader_dir,
            checkpoint_dir,
            draft_weights_path,
            EngineRuntimeOptions {
                num_kv_blocks,
                ..Default::default()
            },
        )
    }

    /// Initializes the production runtime with explicit KV block budget, INT8 KV precision,
    /// and optional persistent SSD prefix cache without transient BF16 allocation.
    pub fn new_with_options(
        descriptor: ModelArchDescriptor,
        shader_dir: &Path,
        checkpoint_dir: &Path,
        draft_weights_path: Option<&Path>,
        options: EngineRuntimeOptions,
    ) -> Result<Self, String> {
        let block_size_tokens = 16u32;
        let num_kv_blocks = options.num_kv_blocks.max(64);
        let mut executor = MetalExecutor::new_production_with_kv_quant(
            &descriptor,
            shader_dir,
            checkpoint_dir,
            num_kv_blocks,
            block_size_tokens,
            options.kv_quant_int8,
        )
        .map_err(|err| format!("unable to initialize the Metal executor: {err}"))?;
        let tokenizer = Arc::new(
            VyomTokenizer::from_checkpoint_dir(checkpoint_dir)
                .map_err(|err| format!("unable to load the checkpoint tokenizer: {err}"))?,
        );

        let kv_mgr = PagedKvCacheManager::new_with_recurrent_slots(
            num_kv_blocks,
            128,
            block_size_tokens,
            executor.recurrent_snapshot_slots,
        );
        let scheduler = OrcaMachineScheduler::new(
            InstanceRole::ColocatedHybrid,
            descriptor.layers.len() as u32,
            4096,
            8, // 8 blocks * 16 tokens = 128 tokens threshold before split-K
            ServiceLevelObjective::default(),
            kv_mgr,
        );

        let draft_engine = Self::build_draft_engine(
            &descriptor,
            &mut executor,
            checkpoint_dir,
            draft_weights_path,
        );

        let mut rt = Self {
            descriptor,
            scheduler,
            executor,
            tokenizer,
            draft_engine,
            prompt_lookup: None,
            prompt_lookup_states: HashMap::new(),
            draft_model: None,
            dflash_drafter: None,
            draft_rng: DeterministicRng::new(0xCAFEBABE),
            decode_plan_workspace: FlashInferSchedulePlan::empty(),
            metrics: Arc::new(ServerMetrics::default()),
            checkpoint_dir: Some(checkpoint_dir.to_path_buf()),
            ssd_cache: None,
            ssd_cache_hit_blocks: 0,
            last_synced_radix_hits: 0,
            last_synced_radix_total: 0,
            last_synced_ssd_hits: 0,
            req_start_times: HashMap::new(),
            total_tokens_emitted: 0,
            spec_steps: 0,
            total_drafted: 0,
            total_accepted: 0,
            spec_decode_steps: 0,
            spec_decode_tokens_emitted: 0,
        };

        if options.persistent_cache && options.max_cache_disk_bytes > 0 {
            let cache_root = options.cache_dir.unwrap_or_else(default_ssd_cache_dir);
            rt.enable_persistent_cache(&cache_root, options.max_cache_disk_bytes)?;
        }
        Ok(rt)
    }

    /// Creates a test runtime with synthetic GPU weights, allowing E2E execution of
    /// orca_batch_worker_loop and step_orca_iteration without requiring physical checkpoint files.
    pub fn new_synthetic(
        descriptor: ModelArchDescriptor,
        shader_dir: &Path,
        tokenizer: Arc<VyomTokenizer>,
    ) -> Result<Self, String> {
        Self::new_synthetic_with_options(descriptor, shader_dir, tokenizer, 512, false)
    }

    /// Creates a synthetic test runtime with configurable KV block count and BF16/INT8 KV mode.
    pub fn new_synthetic_with_options(
        descriptor: ModelArchDescriptor,
        shader_dir: &Path,
        tokenizer: Arc<VyomTokenizer>,
        num_kv_blocks: u32,
        kv_quant_int8: bool,
    ) -> Result<Self, String> {
        let num_kv_blocks = num_kv_blocks.max(1);
        let executor = MetalExecutor::new_with_kv_quant(
            &descriptor,
            shader_dir,
            None,
            num_kv_blocks,
            16,
            kv_quant_int8,
        )
        .map_err(|err| format!("unable to initialize synthetic Metal executor: {err}"))?;
        let kv_mgr = PagedKvCacheManager::new_with_recurrent_slots(
            num_kv_blocks,
            128,
            16,
            executor.recurrent_snapshot_slots,
        );
        let scheduler = OrcaMachineScheduler::new(
            InstanceRole::ColocatedHybrid,
            descriptor.layers.len() as u32,
            4096,
            8,
            ServiceLevelObjective::default(),
            kv_mgr,
        );

        Ok(Self {
            descriptor,
            scheduler,
            executor,
            tokenizer,
            draft_engine: None,
            prompt_lookup: None,
            prompt_lookup_states: HashMap::new(),
            draft_model: None,
            dflash_drafter: None,
            draft_rng: DeterministicRng::new(0xCAFEBABE),
            decode_plan_workspace: FlashInferSchedulePlan::empty(),
            metrics: Arc::new(ServerMetrics::default()),
            checkpoint_dir: None,
            ssd_cache: None,
            ssd_cache_hit_blocks: 0,
            last_synced_radix_hits: 0,
            last_synced_radix_total: 0,
            last_synced_ssd_hits: 0,
            req_start_times: HashMap::new(),
            total_tokens_emitted: 0,
            spec_steps: 0,
            total_drafted: 0,
            total_accepted: 0,
            spec_decode_steps: 0,
            spec_decode_tokens_emitted: 0,
        })
    }

    /// Builds EAGLE only from an explicitly supplied, trained draft-head artifact.
    /// Missing, malformed, and incompatible artifacts leave speculation disabled.
    pub(crate) fn build_draft_engine(
        descriptor: &ModelArchDescriptor,
        executor: &mut MetalExecutor,
        checkpoint_dir: &Path,
        explicit_draft_path: Option<&Path>,
    ) -> Option<EagleDraftEngine> {
        let h = descriptor.hidden_size as usize;
        let vocab = descriptor.vocab_size as usize;

        let artifact_path = if let Some(p) = explicit_draft_path {
            p.to_path_buf()
        } else {
            let default_p = checkpoint_dir.join("vyom_eagle_draft_v1.bin");
            if !default_p.exists() {
                return None;
            }
            default_p
        };

        let draft_weights = match std::fs::read(&artifact_path) {
            Ok(data) => data,
            Err(err) => {
                eprintln!(
                    "Vyom: speculative decoding disabled; failed to read draft head artifact at {}: {err}",
                    artifact_path.display()
                );
                return None;
            }
        };

        // Release integrity check: If vyom-artifact-manifest.json exists, verify checksum strictly
        let manifest_path = checkpoint_dir.join("vyom-artifact-manifest.json");
        if manifest_path.is_file() {
            let manifest_bytes = match std::fs::read(&manifest_path) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!(
                        "Vyom integrity failure: failed to read manifest at {}: {err}",
                        manifest_path.display()
                    );
                    return None;
                }
            };
            let manifest_json: serde_json::Value = match serde_json::from_slice(&manifest_bytes) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!(
                        "Vyom integrity failure: malformed manifest JSON at {}: {err}",
                        manifest_path.display()
                    );
                    return None;
                }
            };
            let Some(spec_file) = manifest_json.get("speculative_draft_file") else {
                eprintln!(
                    "Vyom integrity failure: manifest missing 'speculative_draft_file' entry"
                );
                return None;
            };
            let Some(expected_hash) = spec_file.get("sha256").and_then(|h| h.as_str()) else {
                eprintln!(
                    "Vyom integrity failure: manifest missing 'sha256' string for draft file"
                );
                return None;
            };

            let mut context = ring::digest::Context::new(&ring::digest::SHA256);
            context.update(&draft_weights);
            let computed_hash: String = context
                .finish()
                .as_ref()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            if computed_hash != expected_hash {
                eprintln!(
                    "Vyom release integrity error: draft head checksum mismatch!\n  Expected: {}\n  Computed: {}",
                    expected_hash, computed_hash
                );
                return None;
            }
            println!(
                "Vyom: Verified EAGLE draft head artifact integrity against manifest (SHA-256: {}...)",
                &expected_hash[..12]
            );
        }

        let mut engine =
            EagleDraftEngine::new_gpu_backed(h, vocab, vec![0.0; h * (2 * h)], vec![0.0; h * h])
                .ok()?;
        if let Err(err) = engine.load_weights(&draft_weights) {
            eprintln!(
                "Vyom: speculative decoding disabled; invalid trained draft head {}: {err}",
                artifact_path.display()
            );
            return None;
        }

        if !engine.is_trained {
            let allow_untrained = std::env::var("VYOM_ALLOW_UNTRAINED_DRAFT")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if !allow_untrained {
                eprintln!(
                    "Vyom: speculative decoding disabled; draft head at {} is marked untrained (is_trained=0). Train it using vyom_train_draft or set VYOM_ALLOW_UNTRAINED_DRAFT=1 to override.",
                    artifact_path.display()
                );
                return None;
            }
            eprintln!(
                "Vyom: WARNING: Loading untrained EAGLE draft head from {} because VYOM_ALLOW_UNTRAINED_DRAFT=1 is set.",
                artifact_path.display()
            );
        }

        if let Err(err) = executor
            .load_eagle_draft_weights(&engine.fc_fuse_weights, &engine.decoder_layer_weights)
        {
            eprintln!(
                "Vyom: speculative decoding disabled; failed to load draft head weights to GPU: {err}"
            );
            return None;
        }
        println!("Vyom: GPU-native EAGLE speculative draft head loaded successfully");
        Some(engine)
    }

    /// Attaches a standalone smaller draft model (e.g. Qwen2.5-0.5B) for two-model speculative decoding.
    pub fn enable_draft_model(
        &mut self,
        draft_descriptor: ModelArchDescriptor,
        shader_dir: &Path,
        draft_checkpoint_dir: &Path,
        ctx_tokens: u32,
    ) -> Result<(), String> {
        let block_size = 16u32;
        let num_blocks = ctx_tokens.div_ceil(block_size).max(64);
        let draft_exec = MetalExecutor::new_production(
            &draft_descriptor,
            shader_dir,
            draft_checkpoint_dir,
            num_blocks,
            block_size,
        )
        .map_err(|e| format!("failed to initialize draft model executor: {e}"))?;
        let draft_kv = PagedKvCacheManager::new(num_blocks, 64, block_size);
        self.draft_model = Some((draft_descriptor, Box::new(draft_exec), draft_kv));
        Ok(())
    }

    /// Attaches a GPU-resident DFlash 2 block-diffusion draft runtime and configures
    /// target hidden-state capture hooks at `target_layer_ids`.
    pub fn enable_dflash2_draft(
        &mut self,
        shader_dir: &Path,
        draft_checkpoint_dir: &Path,
        ctx_tokens: u32,
    ) -> Result<(), String> {
        let drafter = MetalDFlash2Drafter::load(
            shader_dir,
            draft_checkpoint_dir,
            &self.descriptor,
            ctx_tokens,
        )
        .map_err(|e| format!("failed to load DFlash 2 draft runtime: {e}"))?;
        let target_layers = drafter.config.dflash_config.target_layer_ids.clone();
        self.executor
            .set_capture_target_layers(target_layers)
            .map_err(|e| format!("failed to configure target hidden capture: {e}"))?;
        self.dflash_drafter = Some(drafter);
        Ok(())
    }

    /// Attaches a shared `ServerMetrics` instance so Radix and SSD cache telemetry is exposed via `/metrics`.
    pub fn attach_metrics(&mut self, metrics: Arc<ServerMetrics>) {
        self.metrics = metrics;
        self.last_synced_radix_hits = 0;
        self.last_synced_radix_total = 0;
        self.last_synced_ssd_hits = 0;
        self.sync_radix_metrics();
    }

    fn sync_radix_metrics(&mut self) {
        let hits = self.scheduler.radix_prefix_hits_tokens;
        let total = self.scheduler.radix_prefix_total_prompt_tokens;
        let delta_hits = hits.saturating_sub(self.last_synced_radix_hits);
        let delta_total = total.saturating_sub(self.last_synced_radix_total);
        if delta_hits > 0 {
            self.metrics
                .radix_prefix_hits_tokens
                .fetch_add(delta_hits, Ordering::Relaxed);
            self.last_synced_radix_hits = hits;
        }
        if delta_total > 0 {
            self.metrics
                .radix_prefix_total_prompt_tokens
                .fetch_add(delta_total, Ordering::Relaxed);
            self.last_synced_radix_total = total;
        }
        let ssd_hits = self.ssd_cache_hit_blocks;
        let delta_ssd = ssd_hits.saturating_sub(self.last_synced_ssd_hits);
        if delta_ssd > 0 {
            self.metrics
                .ssd_cache_hit_blocks
                .fetch_add(delta_ssd, Ordering::Relaxed);
            self.last_synced_ssd_hits = ssd_hits;
        }
        self.sync_spec_metrics();
    }

    fn sync_spec_metrics(&self) {
        let acceptance_rate = if self.total_drafted == 0 {
            0.0
        } else {
            (self.total_accepted as f64) / (self.total_drafted as f64)
        };
        let mean_tok_per_step = self.mean_tokens_per_step();
        self.metrics
            .record_spec_stats(acceptance_rate, mean_tok_per_step);
    }

    #[inline]
    fn record_first_token_if_needed(&mut self, req_id: u64) {
        if let Some(start) = self.req_start_times.remove(&req_id) {
            self.metrics
                .record_ttft_ms(start.elapsed().as_secs_f64() * 1000.0);
        }
    }

    /// Maximum context tokens configured for this runtime's GPU KV pool.
    #[inline]
    pub fn max_context_tokens(&self) -> u32 {
        self.executor
            .num_kv_blocks
            .saturating_mul(self.executor.block_size_tokens)
    }

    /// Enables persistent content-addressed SSD Radix prefix caching under `cache_root`.
    pub fn enable_persistent_cache(
        &mut self,
        cache_root: &Path,
        max_disk_bytes: u64,
    ) -> Result<(), String> {
        if max_disk_bytes == 0 {
            self.ssd_cache = None;
            return Ok(());
        }
        let block_size = self.executor.block_size_tokens;
        let key = compute_model_cache_key(
            &self.descriptor,
            block_size,
            self.executor.kv_quant_int8,
            self.checkpoint_dir.as_deref(),
        );
        let cache = SsdPrefixCache::open(cache_root, key, block_size, max_disk_bytes)
            .map_err(|e| format!("failed to open SSD prefix cache: {e}"))?;
        self.ssd_cache = Some(cache);
        Ok(())
    }

    /// Toggles per-head INT8 KV-cache compression on the primary executor (2x KV compression),
    /// re-keying `ssd_cache` automatically if active so BF16 and INT8 entries never collide.
    pub fn set_kv_quant_int8(&mut self, enabled: bool) -> Result<(), String> {
        self.executor
            .set_kv_quant_int8(enabled)
            .map_err(|e| format!("failed to toggle INT8 KV quantization: {e}"))?;
        if let Some(existing) = self.ssd_cache.take() {
            let root = existing.cache_root().to_path_buf();
            let max_disk = existing.max_disk_bytes();
            self.enable_persistent_cache(&root, max_disk)?;
        }
        Ok(())
    }

    fn persist_newly_committed_blocks(&self, blocks: Vec<(u64, Vec<u32>, u32)>) {
        let Some(ssd_cache) = self.ssd_cache.as_ref().filter(|c| c.is_enabled()) else {
            return;
        };
        for (prefix_hash, block_tokens, phys_blk) in blocks {
            if ssd_cache.contains_block(prefix_hash) {
                continue;
            }
            if let Ok(payload) = self
                .executor
                .export_kv_block_bytes(&self.descriptor, phys_blk)
            {
                let _ = ssd_cache.save_block(prefix_hash, &block_tokens, &payload);
            }
        }
    }

    /// Restores missing prefix KV blocks from SSD into GPU memory right before `schedule_next_iteration()`.
    /// Pins existing RAM prefix blocks AND newly restored SSD blocks in `pinned_guards` (`ref_count >= 1`)
    /// so `allocate_block_or_evict()` can never evict an ancestor block mid-restore.
    fn restore_ssd_prefix_before_schedule(&mut self) -> Vec<u32> {
        let Some(ssd_enabled) = self.ssd_cache.as_ref().map(|c| c.is_enabled()) else {
            return Vec::new();
        };
        if !ssd_enabled {
            return Vec::new();
        }
        let Some(prompt) = self
            .scheduler
            .peek_next_pending_prompt()
            .map(|p| p.to_vec())
        else {
            return Vec::new();
        };
        let blk_sz = self.scheduler.kv_manager.gpu_allocator.block_size_tokens() as usize;
        if blk_sz == 0 || prompt.len() <= blk_sz {
            return Vec::new();
        }

        let ram_blocks = self.scheduler.kv_manager.ram_matched_full_blocks(&prompt);
        if (ram_blocks + 1) * blk_sz >= prompt.len() {
            return Vec::new();
        }

        // Guardrail 1: Pin all existing RAM prefix blocks first so empty `free_list` eviction
        // during SSD restore can never evict `0..ram_blocks`.
        let (mut pinned_guards, _) = match self
            .scheduler
            .kv_manager
            .radix_cache
            .match_prefix(&prompt, &mut self.scheduler.kv_manager.gpu_allocator)
        {
            Ok(res) => res,
            Err(_) => return Vec::new(),
        };

        let hashes = compute_prefix_hashes(&prompt, blk_sz);
        let total_needed_blocks = prompt.len().div_ceil(blk_sz);
        let payload_len = self.executor.kv_block_payload_bytes(&self.descriptor);

        for (blk_idx, &prefix_hash) in hashes.iter().enumerate().skip(pinned_guards.len()) {
            if (blk_idx + 1) * blk_sz >= prompt.len() {
                break;
            }
            let remaining_suffix = total_needed_blocks.saturating_sub(blk_idx + 1);
            if self
                .scheduler
                .kv_manager
                .gpu_allocator
                .num_available_blocks()
                < 1 + remaining_suffix
            {
                break;
            }

            let chunk = &prompt[blk_idx * blk_sz..(blk_idx + 1) * blk_sz];
            let Some(payload) = self
                .ssd_cache
                .as_ref()
                .and_then(|c| c.load_block(prefix_hash, chunk, payload_len).ok().flatten())
            else {
                break;
            };

            let Ok(phys_blk) = self.scheduler.kv_manager.allocate_block_or_evict() else {
                break;
            };
            pinned_guards.push(phys_blk);

            if self
                .executor
                .import_kv_block_bytes(&self.descriptor, phys_blk, &payload)
                .is_err()
                || self
                    .scheduler
                    .kv_manager
                    .insert_restored_prefix_block(
                        &prompt[..(blk_idx + 1) * blk_sz],
                        phys_blk,
                        prefix_hash,
                    )
                    .is_err()
            {
                break;
            }
            self.ssd_cache_hit_blocks += 1;
        }

        pinned_guards
    }

    #[inline]
    pub fn mean_tokens_per_step(&self) -> f64 {
        if self.spec_decode_steps == 0 {
            1.0
        } else {
            (self.spec_decode_tokens_emitted as f64) / (self.spec_decode_steps as f64)
        }
    }

    #[inline]
    pub fn speculative_acceptance_pct(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            100.0 * (self.total_accepted as f64) / (self.total_drafted as f64)
        }
    }

    fn reset_spec_telemetry(&mut self) {
        self.spec_steps = 0;
        self.total_drafted = 0;
        self.total_accepted = 0;
        self.spec_decode_steps = 0;
        self.spec_decode_tokens_emitted = 0;
    }

    fn cleanup_request_spec_state(&mut self, req_id: u64) {
        self.req_start_times.remove(&req_id);
        self.prompt_lookup_states.remove(&req_id);
        if let Some((_, _, draft_kv)) = self.draft_model.as_mut() {
            let _ = draft_kv.free_sequence(req_id);
        }
        if let Some(dflash) = self.dflash_drafter.as_mut() {
            dflash.reset_request(req_id);
        }
    }

    #[inline]
    fn supports_linear_speculation(&self) -> bool {
        self.descriptor.layers.iter().all(|layer| {
            matches!(
                layer.seq_mixer,
                vyom_core::descriptor::SequenceMixerDescriptor::GroupedQueryAttention { .. }
            ) && matches!(
                layer.channel_mixer,
                vyom_core::descriptor::ChannelMixerDescriptor::DenseMlp { .. }
            )
        })
    }

    fn max_linear_draft_budget(&self, req_id: u64, pos: usize) -> usize {
        if pos == 0 {
            return 0;
        }
        let Some((generated_len, max_new)) = self.scheduler.request_generation_progress(req_id)
        else {
            return 0;
        };
        let rem_new = max_new.saturating_sub(generated_len + 1);
        let max_ctx = (self.descriptor.max_position_embeddings as usize)
            .min(self.executor.rope_max_seq_len as usize);
        let rem_ctx = max_ctx.saturating_sub(pos + 1);
        let blk_sz = self.scheduler.kv_manager.gpu_allocator.block_size_tokens() as usize;
        let tail_free = ((pos + 1).div_ceil(blk_sz) * blk_sz).saturating_sub(pos + 1);
        let alloc_free = self
            .scheduler
            .kv_manager
            .gpu_allocator
            .num_available_blocks()
            * blk_sz;
        let free_kv = tail_free + alloc_free;
        15.min(rem_new).min(rem_ctx).min(free_kv)
    }

    async fn draft_tokens_for_single_pass(
        &mut self,
        req_id: u64,
        pos: usize,
        current_input_tok: u32,
        max_draft: usize,
    ) -> (Vec<u32>, Option<usize>) {
        if max_draft == 0 {
            return (Vec::new(), None);
        }
        let Some(ctx) = self.scheduler.context_tokens(req_id) else {
            return (Vec::new(), None);
        };
        if ctx.len() != pos + 1 {
            return (Vec::new(), None);
        }

        if let Some(dflash) = self.dflash_drafter.as_mut() {
            let drafted = dflash
                .draft_block(
                    &self.executor,
                    req_id,
                    current_input_tok,
                    pos as u32,
                    max_draft,
                )
                .await
                .unwrap_or_default();
            return (drafted, None);
        }

        if self.draft_model.is_some() {
            const DRAFT_MODEL_STEPS: usize = 5;
            let eos_id = self.tokenizer.eos_token_id;
            let draft_limit = max_draft.min(DRAFT_MODEL_STEPS);
            let Some((draft_desc, draft_exec, draft_kv)) = self.draft_model.as_mut() else {
                return (Vec::new(), None);
            };
            let greedy_cfg = SamplingConfig {
                vocab_size: draft_desc.vocab_size,
                greedy: 1,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                rng_seed: 0,
            };

            if !draft_kv.contains_sequence(req_id) {
                let prefix_toks = &ctx[..pos];
                if draft_kv.allocate_sequence(req_id, prefix_toks).is_ok()
                    && !prefix_toks.is_empty()
                {
                    let positions: Vec<u32> = (0..pos as u32).collect();
                    if let Ok(prefill_plan) =
                        draft_kv.build_deduplicated_prefill_layout(req_id, 0, pos as u32, 64)
                    {
                        let _ = draft_exec
                            .forward_prefill_batch(
                                draft_desc,
                                prefix_toks,
                                &positions,
                                &prefill_plan,
                                greedy_cfg,
                            )
                            .await;
                    }
                }
            } else if let Some(cur_len) = draft_kv.sequence_len(req_id) {
                let cur_len = cur_len as usize;
                if cur_len > pos {
                    let _ = draft_kv.rollback_sequence(req_id, pos as u32);
                } else if cur_len < pos {
                    for (offset, &tok) in ctx[cur_len..pos].iter().enumerate() {
                        let abs_pos = (cur_len + offset) as u32;
                        if draft_kv.append_token_slot(req_id).is_ok()
                            && let Ok(plan) = draft_kv.build_schedule_plan(&[req_id], 64)
                        {
                            let _ = draft_exec
                                .forward_and_sample(
                                    draft_desc,
                                    &plan,
                                    &[tok],
                                    &[abs_pos],
                                    greedy_cfg,
                                )
                                .await;
                        }
                    }
                }
            }

            let mut drafted = Vec::with_capacity(draft_limit);
            let mut cur_tok = current_input_tok;
            for step in 0..draft_limit {
                let step_pos = (pos + step) as u32;
                if draft_kv.append_token_slot(req_id).is_err() {
                    break;
                }
                let Ok(plan) = draft_kv.build_schedule_plan(&[req_id], 64) else {
                    break;
                };
                match draft_exec
                    .forward_and_sample(draft_desc, &plan, &[cur_tok], &[step_pos], greedy_cfg)
                    .await
                {
                    Ok(next_tok) => {
                        drafted.push(next_tok);
                        if next_tok == eos_id {
                            break;
                        }
                        cur_tok = next_tok;
                    }
                    Err(_) => break,
                }
            }
            return (drafted, Some(pos));
        }

        if let Some(drafter) = self.prompt_lookup.as_ref() {
            if max_draft < drafter.min_draft_len {
                return (Vec::new(), None);
            }
            let state = self.prompt_lookup_states.entry(req_id).or_default();
            let drafted = drafter.sync_and_draft_with_limit(state, &ctx, max_draft);
            return (drafted, None);
        }

        (Vec::new(), None)
    }

    async fn verify_and_extract_linear_chain(
        &mut self,
        req_id: u64,
        pos: usize,
        verify_tokens: &[u32],
        draft_tokens: &[u32],
        stream_state: &ActiveStreamState,
    ) -> Result<(Vec<u32>, usize), String> {
        let prefix_plan = self
            .scheduler
            .kv_manager
            .build_prefix_schedule_plan(req_id, pos as u32, self.scheduler.max_blocks_per_cta)
            .map_err(|e| format!("prefix schedule plan failed: {e}"))?;

        let n = verify_tokens.len();
        let mut tree_mask = vec![false; n * n];
        for i in 0..n {
            for j in 0..=i {
                tree_mask[i * n + j] = true;
            }
        }
        let tree_positions: Vec<u32> = (0..n).map(|i| (pos + i) as u32).collect();
        let eos_id = self.tokenizer.eos_token_id;
        let rep_pen = stream_state.repetition_penalty;

        if stream_state.temperature <= 1e-5 && (rep_pen - 1.0).abs() <= 1e-4 {
            let preds = self
                .executor
                .forward_tree_verify_greedy(
                    &self.descriptor,
                    &prefix_plan,
                    verify_tokens,
                    &tree_mask,
                    &tree_positions,
                )
                .await
                .map_err(|e| format!("greedy tree verification failed: {e}"))?;

            let mut accepted = 0usize;
            let mut emitted = Vec::with_capacity(n);
            for (i, &dtok) in draft_tokens.iter().enumerate() {
                let t_i = preds[i];
                emitted.push(t_i);
                if t_i != dtok || t_i == eos_id {
                    break;
                }
                accepted += 1;
            }
            if accepted == draft_tokens.len() {
                emitted.push(preds[draft_tokens.len()]);
            }
            return Ok((emitted, accepted));
        }

        let (target_logits, _) = self
            .executor
            .forward_tree_logits(
                &self.descriptor,
                &prefix_plan,
                verify_tokens,
                &tree_mask,
                &tree_positions,
            )
            .await
            .map_err(|e| format!("tree logits verification failed: {e}"))?;

        let mut hist = if (rep_pen - 1.0).abs() > 1e-4 {
            self.scheduler.context_tokens(req_id).unwrap_or_default()
        } else {
            Vec::new()
        };

        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(n);
        for i in 0..=draft_tokens.len() {
            let samp_cfg = self.make_sampling_config(
                req_id,
                (pos + i) as u32,
                stream_state.temperature,
                stream_state.top_p,
                stream_state.top_k,
                stream_state.seed,
            );
            let probs = MetalExecutor::build_filtered_token_probs(
                &target_logits[i],
                &samp_cfg,
                rep_pen,
                &hist,
            );

            if samp_cfg.greedy != 0 || stream_state.temperature <= 1e-5 || probs.len() == 1 {
                let t_i = probs.first().map(|&(t, _)| t).unwrap_or(0);
                emitted.push(t_i);
                if i < draft_tokens.len() {
                    if t_i != draft_tokens[i] || t_i == eos_id {
                        break;
                    }
                    accepted += 1;
                    if !hist.is_empty() {
                        hist.push(t_i);
                    }
                }
                continue;
            }

            if i < draft_tokens.len() {
                let dtok = draft_tokens[i];
                let p_d = probs
                    .iter()
                    .find(|&&(t, _)| t == dtok)
                    .map(|&(_, p)| p)
                    .unwrap_or(0.0);
                let u = self.draft_rng.next_f32();
                if u < p_d && dtok != eos_id {
                    emitted.push(dtok);
                    accepted += 1;
                    if !hist.is_empty() {
                        hist.push(dtok);
                    }
                    continue;
                }

                // Sample correction token from residual distribution (p - 1_d)_+.
                let res_sum: f32 = probs
                    .iter()
                    .filter(|&&(t, _)| t != dtok)
                    .map(|&(_, p)| p)
                    .sum();
                let correction = if res_sum > 1e-12 {
                    let mut target = self.draft_rng.next_f32() * res_sum;
                    let mut chosen = probs
                        .iter()
                        .find(|&&(t, _)| t != dtok)
                        .map(|&(t, _)| t)
                        .unwrap_or(probs[0].0);
                    for &(t, p) in &probs {
                        if t == dtok {
                            continue;
                        }
                        target -= p;
                        if target <= 0.0 {
                            chosen = t;
                            break;
                        }
                    }
                    chosen
                } else {
                    probs[0].0
                };
                emitted.push(correction);
                break;
            } else {
                let mut target = self.draft_rng.next_f32();
                let mut bonus = probs[0].0;
                for &(t, p) in &probs {
                    target -= p;
                    if target <= 0.0 {
                        bonus = t;
                        break;
                    }
                }
                emitted.push(bonus);
            }
        }

        Ok((emitted, accepted))
    }

    async fn try_single_pass_linear_speculation(
        &mut self,
        active_streams: &mut HashMap<u64, ActiveStreamState>,
        req_id: u64,
        current_input_tok: u32,
    ) -> Option<bool> {
        let stream_snapshot = active_streams.get(&req_id).cloned()?;
        if stream_snapshot.json_constraint.is_some() {
            return None;
        }
        let pos = stream_snapshot.start_pos;
        if pos == 0 {
            return None;
        }
        let max_draft = self.max_linear_draft_budget(req_id, pos);
        let (draft_tokens, prev_draft_prefix_len) = self
            .draft_tokens_for_single_pass(req_id, pos, current_input_tok, max_draft)
            .await;

        let min_req = if self.dflash_drafter.is_some() || self.draft_model.is_some() {
            1
        } else {
            self.prompt_lookup
                .as_ref()
                .map(|d| d.min_draft_len)
                .unwrap_or(1)
        };
        if draft_tokens.len() < min_req || draft_tokens.is_empty() {
            return None;
        }

        let should_emit = self
            .scheduler
            .will_emit_current_iteration_token(req_id)
            .unwrap_or(false);
        if let Some(state) = active_streams.get_mut(&req_id) {
            state.start_pos += 1;
        }

        let mut verify_tokens = Vec::with_capacity(draft_tokens.len() + 1);
        verify_tokens.push(current_input_tok);
        verify_tokens.extend_from_slice(&draft_tokens);

        let spec_step_start = Instant::now();
        let (emitted, accepted) = match self
            .verify_and_extract_linear_chain(
                req_id,
                pos,
                &verify_tokens,
                &draft_tokens,
                &stream_snapshot,
            )
            .await
        {
            Ok(res) => res,
            Err(err) => {
                eprintln!("Vyom single-pass speculative verify failed for request {req_id}: {err}");
                let _ = self.scheduler.abort_request(req_id);
                active_streams.remove(&req_id);
                self.cleanup_request_spec_state(req_id);
                return Some(true);
            }
        };

        let primary_tok = emitted[0];
        let finished_primary = match self
            .scheduler
            .commit_iteration_outputs(&[(req_id, primary_tok)], current_timestamp_us())
        {
            Ok((done, _)) => done,
            Err(err) => {
                eprintln!("Vyom speculative primary commit failed for request {req_id}: {err}");
                let _ = self.scheduler.abort_request(req_id);
                active_streams.remove(&req_id);
                self.cleanup_request_spec_state(req_id);
                return Some(true);
            }
        };

        if should_emit && let Some(state) = active_streams.get(&req_id) {
            if state.tx.send(primary_tok).is_err() {
                let _ = self.scheduler.abort_request(req_id);
                active_streams.remove(&req_id);
                self.cleanup_request_spec_state(req_id);
                return Some(true);
            }
            self.record_first_token_if_needed(req_id);
            self.total_tokens_emitted += 1;
        }

        if !finished_primary.is_empty() {
            if let Some(state) = self.prompt_lookup_states.get_mut(&req_id) {
                state.record_outcome(draft_tokens.len(), accepted);
            }
            self.spec_steps += 1;
            self.total_drafted += draft_tokens.len() as u64;
            self.total_accepted += accepted as u64;
            self.spec_decode_steps += 1;
            self.spec_decode_tokens_emitted += 1;
            let elapsed_s = spec_step_start.elapsed().as_secs_f64();
            if elapsed_s > 1e-6 {
                self.metrics.record_decode_tok_s(1.0 / elapsed_s);
            }
            self.sync_spec_metrics();
            active_streams.remove(&req_id);
            self.cleanup_request_spec_state(req_id);
            return Some(true);
        }

        let bonus_slice = &emitted[1..];
        let (committed_bonus, finished_bonus) = if !bonus_slice.is_empty() {
            match self
                .scheduler
                .commit_speculative_bonus_tokens(req_id, bonus_slice)
            {
                Ok(res) => res,
                Err(err) => {
                    eprintln!("Vyom speculative bonus commit failed for request {req_id}: {err}");
                    let _ = self.scheduler.abort_request(req_id);
                    active_streams.remove(&req_id);
                    self.cleanup_request_spec_state(req_id);
                    return Some(true);
                }
            }
        } else {
            (Vec::new(), None)
        };

        // Commit GPU K/V for nodes `0..=committed_bonus.len()` into slots `pos..=pos+committed_bonus.len()`.
        // Crucially, even when `accepted == 0` (`committed_bonus.is_empty()`), node `0` MUST be
        // written to slot `pos` because the single-token M=1 pass was skipped.
        if finished_bonus.is_none() {
            let mut kv_nodes = Vec::with_capacity(committed_bonus.len() + 1);
            for node_idx in 0..=committed_bonus.len() {
                let cache_pos = (pos + node_idx) as u32;
                let Ok((phys_blk_id, slot_in_blk)) = self
                    .scheduler
                    .kv_manager
                    .block_for_position(req_id, cache_pos)
                else {
                    let _ = self.scheduler.abort_request(req_id);
                    active_streams.remove(&req_id);
                    self.cleanup_request_spec_state(req_id);
                    return Some(true);
                };
                kv_nodes.push((node_idx as u32, phys_blk_id, slot_in_blk));
            }
            if let Err(err) = self
                .executor
                .commit_speculative_kv(&self.descriptor, &kv_nodes)
            {
                eprintln!("Vyom GPU KV scatter failed for request {req_id}: {err}");
                let _ = self.scheduler.abort_request(req_id);
                active_streams.remove(&req_id);
                self.cleanup_request_spec_state(req_id);
                return Some(true);
            }
        }

        if let Some(state) = active_streams.get(&req_id).cloned() {
            for &bonus_tok in &committed_bonus {
                if state.tx.send(bonus_tok).is_err() {
                    let _ = self.scheduler.abort_request(req_id);
                    active_streams.remove(&req_id);
                    self.cleanup_request_spec_state(req_id);
                    return Some(true);
                }
                self.total_tokens_emitted += 1;
            }
        }
        if let Some(state) = active_streams.get_mut(&req_id) {
            state.start_pos += committed_bonus.len();
        }

        if let Some(state) = self.prompt_lookup_states.get_mut(&req_id) {
            state.record_outcome(draft_tokens.len(), accepted);
        }
        self.spec_steps += 1;
        self.total_drafted += draft_tokens.len() as u64;
        self.total_accepted += accepted as u64;
        self.spec_decode_steps += 1;
        let step_emitted = 1 + committed_bonus.len();
        self.spec_decode_tokens_emitted += step_emitted as u64;
        let elapsed_s = spec_step_start.elapsed().as_secs_f64();
        if elapsed_s > 1e-6 {
            self.metrics
                .record_decode_tok_s(step_emitted as f64 / elapsed_s);
        }
        self.sync_spec_metrics();

        if finished_bonus.is_some() {
            active_streams.remove(&req_id);
            self.cleanup_request_spec_state(req_id);
        } else {
            if let Some(ctx) = self.scheduler.context_tokens(req_id) {
                let computed_len = pos + 1 + committed_bonus.len();
                if let Ok(newly) = self
                    .scheduler
                    .kv_manager
                    .commit_computed_prefix_returning_new(req_id, &ctx, computed_len)
                {
                    self.persist_newly_committed_blocks(newly);
                }
            }
            if let Some(dflash) = self.dflash_drafter.as_mut() {
                dflash.record_pending_target_hidden(req_id, pos as u32, 1 + committed_bonus.len());
            }
            if let (Some((_, _, draft_kv)), Some(base)) =
                (self.draft_model.as_mut(), prev_draft_prefix_len)
                && let Some(cur_len) = draft_kv.sequence_len(req_id)
            {
                let keep_len = ((base + 1 + committed_bonus.len()) as u32).min(cur_len);
                let _ = draft_kv.rollback_sequence(req_id, keep_len);
            }
        }

        Some(true)
    }

    #[inline]
    fn make_sampling_config(
        &self,
        req_id: u64,
        pos: u32,
        temp: f32,
        top_p: f32,
        top_k: u32,
        seed: Option<u32>,
    ) -> SamplingConfig {
        SamplingConfig {
            vocab_size: self.descriptor.vocab_size,
            greedy: u32::from(temp <= 1e-5),
            temperature: temp,
            top_p,
            top_k,
            rng_seed: seed.unwrap_or(req_id as u32).wrapping_add(pos),
        }
    }

    /// Executes a single iteration tick across all concurrently running requests in the ORCA batch.
    pub async fn step_orca_iteration(
        &mut self,
        active_streams: &mut HashMap<u64, ActiveStreamState>,
    ) -> bool {
        let pinned_guards = self.restore_ssd_prefix_before_schedule();
        let schedule_res = self.scheduler.schedule_next_iteration();
        for guard_blk in pinned_guards {
            let _ = self
                .scheduler
                .kv_manager
                .gpu_allocator
                .free_block(guard_blk);
        }
        let Some(batch) = schedule_res.ok().flatten() else {
            self.sync_radix_metrics();
            return false;
        };
        for &req_id in &batch.selective_batch.scheduled_req_ids {
            self.req_start_times
                .entry(req_id)
                .or_insert_with(Instant::now);
        }
        self.sync_radix_metrics();

        let batch_size = batch.selective_batch.scheduled_req_ids.len();
        let single_decode_spec_active = batch_size == 1
            && batch.selective_batch.attention_request_slices.len() == 1
            && !batch.selective_batch.attention_request_slices[0].3
            && self.draft_engine.is_none()
            && (self.dflash_drafter.is_some()
                || self.prompt_lookup.is_some()
                || self.draft_model.is_some());

        if single_decode_spec_active && self.supports_linear_speculation() {
            let (req_id, tok_offset, _num_toks, _, sched_start_pos) =
                batch.selective_batch.attention_request_slices[0];
            if let Some(state) = active_streams.get_mut(&req_id) {
                state.start_pos = sched_start_pos;
            }
            let current_input_tok = batch.selective_batch.flattened_input_tokens[tok_offset];
            if let Some(done) = self
                .try_single_pass_linear_speculation(active_streams, req_id, current_input_tok)
                .await
            {
                return done;
            }
        }

        let mut primary_outputs = Vec::with_capacity(batch_size);
        let mut client_visible_tokens = HashMap::with_capacity(batch_size);

        let mut decode_req_ids: Vec<u64> = Vec::new();
        let mut decode_tokens: Vec<u32> = Vec::new();
        let mut decode_positions: Vec<u32> = Vec::new();
        let mut decode_samplings: Vec<SamplingConfig> = Vec::new();
        let mut decode_rep_penalties: Vec<f32> = Vec::new();
        let mut decode_histories: Vec<Vec<u32>> = Vec::new();
        let mut decode_req_to_output_idx: HashMap<u64, usize> = HashMap::new();
        let mut req_to_root_feature: HashMap<u64, Vec<f32>> = HashMap::new();

        let mut dflash_captured_node: Option<(u64, u32)> = None;
        let single_req_in_iteration = batch.selective_batch.attention_request_slices.len() == 1;
        let mut prefill_results: Vec<(u64, u32, bool)> = Vec::new();

        for &(req_id, tok_offset, num_toks, is_prefill, sched_start_pos) in
            &batch.selective_batch.attention_request_slices
        {
            let should_emit = self
                .scheduler
                .will_emit_current_iteration_token(req_id)
                .unwrap_or(false);
            let request_state = active_streams.get_mut(&req_id).map(|state| {
                state.start_pos = sched_start_pos + num_toks;
                (
                    state.tx.clone(),
                    state.temperature,
                    state.top_p,
                    state.top_k,
                    state.seed,
                    state.repetition_penalty,
                    sched_start_pos,
                )
            });
            let Some((_, temp, top_p, top_k, seed, rep_pen, start_pos)) = request_state else {
                eprintln!("Vyom scheduler returned unknown request {req_id}; dropping it");
                let _ = self.scheduler.abort_request(req_id);
                active_streams.remove(&req_id);
                continue;
            };

            let req_tokens =
                &batch.selective_batch.flattened_input_tokens[tok_offset..(tok_offset + num_toks)];

            if req_tokens.len() > 1 || (is_prefill && !should_emit) {
                let prefix_plan = self.scheduler.kv_manager.build_deduplicated_prefill_layout(
                    req_id,
                    start_pos as u32,
                    req_tokens.len() as u32,
                    self.scheduler.max_blocks_per_cta,
                );
                let prefix_plan = match prefix_plan {
                    Ok(p) => p,
                    Err(err) => {
                        eprintln!("Vyom request {req_id} failed: {err}");
                        let _ = self.scheduler.abort_request(req_id);
                        active_streams.remove(&req_id);
                        continue;
                    }
                };

                let positions: Vec<u32> = (0..req_tokens.len())
                    .map(|i| (start_pos + i) as u32)
                    .collect();
                let samp_cfg =
                    self.make_sampling_config(req_id, start_pos as u32, temp, top_p, top_k, seed);
                match self
                    .executor
                    .forward_prefill_batch(
                        &self.descriptor,
                        req_tokens,
                        &positions,
                        &prefix_plan,
                        samp_cfg,
                    )
                    .await
                {
                    Ok(mut target_tok) => {
                        if should_emit
                            && active_streams
                                .get(&req_id)
                                .is_some_and(|s| s.json_constraint.is_some())
                        {
                            let eos_id = self.tokenizer.eos_token_id;
                            let vocab_bytes = self.tokenizer.vocab_token_bytes();
                            let history = if (rep_pen - 1.0).abs() > 1e-4 {
                                self.scheduler.context_tokens(req_id).unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                            if let Some(constraint) = active_streams
                                .get_mut(&req_id)
                                .and_then(|s| s.json_constraint.as_mut())
                            {
                                target_tok = self.executor.sample_last_prefill_logits_constrained(
                                    &samp_cfg,
                                    rep_pen,
                                    &history,
                                    eos_id,
                                    constraint,
                                    &vocab_bytes,
                                );
                                if target_tok != eos_id
                                    && let Some(bytes) = vocab_bytes.get(target_tok as usize)
                                    && !bytes.is_empty()
                                {
                                    let _ = constraint.advance(bytes);
                                }
                            }
                        }
                        if should_emit && single_req_in_iteration && self.dflash_drafter.is_some() {
                            dflash_captured_node =
                                Some((req_id, (start_pos + req_tokens.len() - 1) as u32));
                        }
                        prefill_results.push((req_id, target_tok, should_emit));
                    }
                    Err(err) => {
                        eprintln!("Vyom prefill batch failed for request {req_id}: {err}");
                        let _ = self.scheduler.abort_request(req_id);
                        active_streams.remove(&req_id);
                    }
                }
            } else {
                let input_token = req_tokens[0];
                let position = start_pos as u32;
                let samp_cfg =
                    self.make_sampling_config(req_id, position, temp, top_p, top_k, seed);
                let out_idx = primary_outputs.len();
                primary_outputs.push((req_id, 0));
                client_visible_tokens.insert(req_id, should_emit);
                decode_req_to_output_idx.insert(req_id, out_idx);
                decode_req_ids.push(req_id);
                decode_tokens.push(input_token);
                decode_positions.push(position);
                if single_req_in_iteration && self.dflash_drafter.is_some() {
                    dflash_captured_node = Some((req_id, position));
                }
                decode_samplings.push(samp_cfg);
                decode_rep_penalties.push(rep_pen);
                if (rep_pen - 1.0).abs() > 1e-4 {
                    decode_histories
                        .push(self.scheduler.context_tokens(req_id).unwrap_or_default());
                } else {
                    decode_histories.push(Vec::new());
                }
            }
        }

        let decode_batch_start = (!decode_tokens.is_empty()).then(Instant::now);
        let pending_decode = if !decode_tokens.is_empty() {
            match self.scheduler.kv_manager.build_schedule_plan_into(
                &decode_req_ids,
                self.scheduler.max_blocks_per_cta,
                &mut self.decode_plan_workspace,
            ) {
                Ok(()) => match self.executor.submit_forward_and_sample_batch(
                    &self.descriptor,
                    &decode_tokens,
                    &decode_positions,
                    &self.decode_plan_workspace,
                    &decode_samplings,
                    decode_rep_penalties,
                    decode_histories,
                ) {
                    Ok(pending) => Some(pending),
                    Err(err) => {
                        eprintln!("Vyom batched decode submit failed: {err}");
                        for req_id in &decode_req_ids {
                            let _ = self.scheduler.abort_request(*req_id);
                            active_streams.remove(req_id);
                        }
                        None
                    }
                },
                Err(err) => {
                    eprintln!("Vyom decode schedule plan failed: {err}");
                    for req_id in &decode_req_ids {
                        let _ = self.scheduler.abort_request(*req_id);
                        active_streams.remove(req_id);
                    }
                    None
                }
            }
        } else {
            None
        };

        // Depth-2 Overlap: process prefill bookkeeping on CPU while GPU runs the committed decode batch.
        for (req_id, target_tok, should_emit) in prefill_results {
            primary_outputs.push((req_id, target_tok));
            if should_emit {
                client_visible_tokens.insert(req_id, true);
            }
        }

        if let Some(pending) = pending_decode {
            let any_decode_constrained = decode_req_ids.iter().any(|id| {
                active_streams
                    .get(id)
                    .is_some_and(|s| s.json_constraint.is_some())
            });
            let (decode_res, maybe_vocab_bytes) = if any_decode_constrained {
                let eos_id = self.tokenizer.eos_token_id;
                let vocab_bytes = self.tokenizer.vocab_token_bytes();
                let constraints: Vec<Option<&vyom_core::json_schema::JsonSchemaConstraint>> =
                    decode_req_ids
                        .iter()
                        .map(|id| {
                            active_streams
                                .get(id)
                                .and_then(|s| s.json_constraint.as_ref())
                        })
                        .collect();
                let res = self
                    .executor
                    .collect_forward_and_sample_batch_constrained(
                        pending,
                        &constraints,
                        Some(&vocab_bytes),
                        eos_id,
                    )
                    .await;
                (res, Some((vocab_bytes, eos_id)))
            } else {
                let res = self
                    .executor
                    .collect_forward_and_sample_batch(pending)
                    .await;
                (res, None)
            };
            match decode_res {
                Ok(decoded_tokens) => {
                    if let Some(start) = decode_batch_start {
                        let elapsed_s = start.elapsed().as_secs_f64();
                        if !decoded_tokens.is_empty() && elapsed_s > 1e-6 {
                            self.metrics
                                .record_decode_tok_s(decoded_tokens.len() as f64 / elapsed_s);
                        }
                    }
                    let h = self.descriptor.hidden_size as usize;
                    for (i, token) in decoded_tokens.iter().enumerate() {
                        let req_id = decode_req_ids[i];
                        if let Some((ref vocab_bytes, eos_id)) = maybe_vocab_bytes
                            && *token != eos_id
                            && let Some(constraint) = active_streams
                                .get_mut(&req_id)
                                .and_then(|s| s.json_constraint.as_mut())
                            && let Some(bytes) = vocab_bytes.get(*token as usize)
                            && !bytes.is_empty()
                        {
                            let _ = constraint.advance(bytes);
                        }
                        let out_idx = decode_req_to_output_idx[&req_id];
                        primary_outputs[out_idx] = (req_id, *token);
                        if self.draft_engine.is_some() {
                            req_to_root_feature
                                .insert(req_id, self.executor.read_hidden_feature_at(h, i));
                        }
                    }
                }
                Err(err) => {
                    eprintln!("Vyom batched decode failed: {err}");
                    for req_id in &decode_req_ids {
                        let _ = self.scheduler.abort_request(*req_id);
                        active_streams.remove(req_id);
                    }
                }
            }
        }

        let mut newly_committed_ssd = Vec::new();
        for &req_id in &decode_req_ids {
            if let (Some(ctx), Some(seq_len)) = (
                self.scheduler.context_tokens(req_id),
                self.scheduler.kv_manager.sequence_len(req_id),
            ) && let Ok(newly) = self
                .scheduler
                .kv_manager
                .commit_computed_prefix_returning_new(req_id, &ctx, seq_len as usize)
            {
                newly_committed_ssd.extend(newly);
            }
        }

        let mut disconnected_reqs = Vec::new();
        if let Ok((finished_primary, _)) = self
            .scheduler
            .commit_iteration_outputs(&primary_outputs, current_timestamp_us())
        {
            newly_committed_ssd.extend(self.scheduler.take_newly_committed_prefix_blocks());
            self.persist_newly_committed_blocks(newly_committed_ssd);
            for &(req_id, primary_tok) in &primary_outputs {
                if client_visible_tokens.get(&req_id) == Some(&true)
                    && let Some(state) = active_streams.get(&req_id)
                {
                    if state.tx.send(primary_tok).is_err() {
                        disconnected_reqs.push(req_id);
                    } else {
                        self.record_first_token_if_needed(req_id);
                        self.total_tokens_emitted += 1;
                    }
                }
            }
            for req_id in disconnected_reqs {
                eprintln!("Vyom: client disconnected for request {req_id}; reclaiming KV cache");
                let _ = self.scheduler.abort_request(req_id);
                active_streams.remove(&req_id);
                self.cleanup_request_spec_state(req_id);
            }
            for done in finished_primary {
                active_streams.remove(&done.req_id);
                self.cleanup_request_spec_state(done.req_id);
            }
            if let Some((cap_req_id, cap_abs_pos)) = dflash_captured_node
                && active_streams.contains_key(&cap_req_id)
                && let Some(dflash) = self.dflash_drafter.as_mut()
            {
                dflash.record_pending_target_hidden(cap_req_id, cap_abs_pos, 1);
            }
        }

        if single_decode_spec_active && !decode_req_ids.is_empty() {
            self.spec_decode_steps += 1;
            self.spec_decode_tokens_emitted += 1;
        }

        if let Some(ref mut draft_engine) = self.draft_engine
            && batch_size <= 4
        {
            for &(req_id, primary_tok) in &primary_outputs {
                if !self.scheduler.is_request_decoding(req_id) {
                    continue;
                }
                if active_streams
                    .get(&req_id)
                    .is_some_and(|s| s.json_constraint.is_some())
                {
                    continue;
                }

                let Some(root_feature) = req_to_root_feature.get(&req_id) else {
                    continue;
                };

                let topology = if batch_size <= 2 {
                    DraftTreeTopology::canonical_10_token_tree()
                } else {
                    DraftTreeTopology::compact_batch_tree()
                };

                let plan = match self
                    .scheduler
                    .kv_manager
                    .build_schedule_plan(&[req_id], self.scheduler.max_blocks_per_cta)
                {
                    Ok(p) => p,
                    Err(_) => continue,
                };

                match self
                    .executor
                    .speculative_decode(
                        &self.descriptor,
                        &plan,
                        draft_engine,
                        primary_tok,
                        root_feature,
                        &topology,
                        &mut self.draft_rng,
                    )
                    .await
                {
                    Ok(Some((accepted, accepted_node_indices))) if !accepted.is_empty() => {
                        let Ok((committed, finished)) = self
                            .scheduler
                            .commit_speculative_bonus_tokens(req_id, &accepted)
                        else {
                            continue;
                        };
                        let Some(state) = active_streams.get(&req_id).cloned() else {
                            continue;
                        };
                        let tx = state.tx;
                        let start_pos = state.start_pos;

                        if finished.is_none() {
                            let accepted_nodes: Vec<_> = committed
                                .iter()
                                .enumerate()
                                .filter_map(|(index, _)| {
                                    let cache_pos = (start_pos + index) as u32;
                                    let (phys_blk_id, slot_in_blk) = self
                                        .scheduler
                                        .kv_manager
                                        .block_for_position(req_id, cache_pos)
                                        .ok()?;
                                    let tree_node_idx =
                                        accepted_node_indices.get(index).copied().unwrap_or(0);
                                    Some((tree_node_idx, phys_blk_id, slot_in_blk))
                                })
                                .collect();

                            if !accepted_nodes.is_empty()
                                && self
                                    .executor
                                    .commit_speculative_kv(&self.descriptor, &accepted_nodes)
                                    .is_err()
                            {
                                eprintln!(
                                    "Vyom could not commit speculative KV for request {req_id}"
                                );
                                let _ = self.scheduler.abort_request(req_id);
                                active_streams.remove(&req_id);
                                continue;
                            }
                        }

                        let mut client_disconnected = false;
                        for &bonus_tok in &committed {
                            if tx.send(bonus_tok).is_err() {
                                client_disconnected = true;
                                break;
                            }
                            self.total_tokens_emitted += 1;
                        }
                        if client_disconnected {
                            eprintln!(
                                "Vyom: client disconnected during speculative emission for request {req_id}; reclaiming KV cache"
                            );
                            let _ = self.scheduler.abort_request(req_id);
                            active_streams.remove(&req_id);
                            continue;
                        }
                        if let Some(state) = active_streams.get_mut(&req_id) {
                            state.start_pos += committed.len();
                        }
                        if finished.is_some() {
                            active_streams.remove(&req_id);
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    /// Runs a physical hardware benchmark reporting prefill TTFT and decode TPOT on real English prompts.
    pub async fn run_hardware_benchmark(&mut self) -> BenchmarkReport {
        println!(
            "\n=========================================================================================="
        );
        println!(" Vyom Empirical Hardware Benchmark (Apple Silicon / Metal)");
        let num_heads = self
            .descriptor
            .layers
            .first()
            .and_then(|l| match &l.seq_mixer {
                vyom_core::descriptor::SequenceMixerDescriptor::GroupedQueryAttention {
                    num_q_heads,
                    ..
                } => Some(*num_q_heads),
                _ => None,
            })
            .unwrap_or(0);
        println!(
            " Model: {} ({} layers, hidden_size={}, num_heads={})",
            self.descriptor.model_name,
            self.descriptor.layers.len(),
            self.descriptor.hidden_size,
            num_heads
        );
        let speculation_enabled = self.draft_engine.is_some();
        println!(
            " Speculative Acceleration: {}",
            if speculation_enabled {
                "ENABLED (EAGLE Medusa Draft Tree)"
            } else {
                "DISABLED"
            }
        );
        println!(
            "=========================================================================================="
        );

        let prompts = [
            (
                64,
                "The quick brown fox jumps over the lazy dog. Artificial intelligence inference on Apple \
                 Silicon requires high memory bandwidth and low latency execution. Unified memory allows \
                 the GPU and CPU to share the same physical address space without PCIe bus transfers. \
                 Modern LLMs utilize multi-head attention and grouped-query attention to optimize cache efficiency.",
            ),
            (
                256,
                "In computer architecture, unified memory architecture (UMA) refers to a design where the \
                 CPU and GPU share a common system memory. Apple's Silicon processors, beginning with the M1, \
                 implement a wide, high-bandwidth unified memory subsystem directly integrated into the SoC package. \
                 This design provides up to 800 GB/s of bandwidth on Max and Ultra variants, significantly \
                 reducing the data transfer penalties traditionally associated with discrete GPUs connected \
                 via PCI Express. In deep learning inference, memory bandwidth is almost always the primary bottleneck \
                 during the autoregressive decoding phase, where weights must be read from DRAM for every single \
                 generated token. By contrast, the prefill phase is compute-bound, benefiting from high-density \
                 matrix multiplication units such as Apple's Neural Engine and AMX coprocessors. In this benchmark, \
                 we evaluate both phases systematically to establish real-world hardware throughput characteristics. \
                 The attention mechanism further utilizes flash-decoding and paged memory layouts to prevent \
                 fragmentation and sustain high token generation throughput across long sequence lengths.",
            ),
            (
                512,
                "Large language models represent a paradigm shift in artificial intelligence, transforming natural \
                 language understanding and generation through scale and architectural innovation. The core building \
                 block of modern transformer models is the multi-head self-attention mechanism, which computes pairwise \
                 token interactions across an input sequence. While quadratically complex with respect to sequence length, \
                 attention mechanisms can be efficiently evaluated using block-sparse and tiled computation strategies \
                 that keep intermediate activation matrices inside fast on-chip SRAM caches. When deploying these models \
                 on edge devices like MacBooks and Mac Studios, software engineers must carefully balance computational \
                 efficiency with memory constraints. 4-bit affine quantization compresses large weight matrices into \
                 compact representations, enabling 3-billion to 70-billion parameter models to reside entirely within \
                 the unified memory of modern Apple Silicon SoCs. During prefill, the entire prompt is ingested in parallel, \
                 saturating the GPU cores with matrix multiplications. Once the key-value cache is populated, generation \
                 proceeds autoregressively: the model consumes its own previous output token and emits the next one. \
                 Because each autoregressive step requires streaming the entire model's parameters from memory while performing \
                 only a single vector-matrix multiply per weight block, the maximum generation speed is mathematically bounded \
                 by memory bandwidth. Hardware-specific optimizations, including SIMDgroup matrix instructions and fused \
                 activation kernels, allow inference engines to achieve near-theoretical memory bandwidth saturation. \
                 This benchmark executes multiple iterations across multiple prompt lengths to compute reproducible \
                 P50 and P95 latency distributions, confirming that the engine meets strict production latency requirements.",
            ),
        ];

        let gen_tokens = 64usize;
        let mut samples = Vec::with_capacity(prompts.len());

        for (target_ctx, prompt_text) in prompts {
            let pairs = vec![("user".to_string(), prompt_text.to_string())];
            let full_prompt = match self.tokenizer.encode_chat_messages(&pairs, true) {
                Ok(toks) if !toks.is_empty() => toks,
                _ => self
                    .tokenizer
                    .encode(prompt_text, false)
                    .unwrap_or_else(|_| vec![1]),
            };

            let actual_prompt_len = full_prompt.len();
            let mut ttft_runs: Vec<f64> = Vec::with_capacity(5);
            let mut tpot_runs: Vec<f64> = Vec::with_capacity(5);
            let mut last_generated_ids = Vec::new();

            for run in 0..5 {
                let (tx, mut rx) = mpsc::unbounded_channel();
                let req_id: u64 = 1000 + run as u64;

                self.scheduler.submit_request(InferenceRequest::new(
                    req_id,
                    full_prompt.clone(),
                    gen_tokens,
                    self.tokenizer.eos_token_id,
                    current_timestamp_us(),
                ));

                let mut active_streams = HashMap::new();
                active_streams.insert(
                    req_id,
                    ActiveStreamState {
                        tx,
                        temperature: 0.0,
                        top_p: 1.0,
                        top_k: 50,
                        seed: Some(42),
                        repetition_penalty: 1.0,
                        start_pos: 0,
                        json_constraint: None,
                    },
                );

                self.reset_spec_telemetry();
                let prefill_start = Instant::now();
                while active_streams.contains_key(&req_id)
                    && !self.scheduler.is_request_decoding(req_id)
                {
                    if !self.step_orca_iteration(&mut active_streams).await {
                        break;
                    }
                }
                let ttft_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
                ttft_runs.push(ttft_ms);

                let mut gen_ids = Vec::with_capacity(gen_tokens);
                let decode_start = Instant::now();

                if let Ok(tok) = rx.try_recv()
                    && tok != self.tokenizer.eos_token_id
                {
                    gen_ids.push(tok);
                }

                while active_streams.contains_key(&req_id) {
                    if !self.step_orca_iteration(&mut active_streams).await {
                        break;
                    }
                    while let Ok(tok) = rx.try_recv() {
                        if tok == self.tokenizer.eos_token_id {
                            break;
                        }
                        gen_ids.push(tok);
                    }
                }
                let decode_duration_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
                let actual_gen = gen_ids.len().max(1);
                let tpot_ms = decode_duration_ms / (actual_gen as f64);
                tpot_runs.push(tpot_ms);

                if run == 4 {
                    last_generated_ids = gen_ids;
                }
            }

            ttft_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            tpot_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());

            let median_ttft = percentile(&ttft_runs, 50.0);
            let p50_ttft = percentile(&ttft_runs, 50.0);
            let p95_ttft = percentile(&ttft_runs, 95.0);
            let prefill_tok_s = (actual_prompt_len as f64) / (median_ttft / 1000.0).max(1e-6);

            let median_tpot = percentile(&tpot_runs, 50.0);
            let p50_tpot = percentile(&tpot_runs, 50.0);
            let p95_tpot = percentile(&tpot_runs, 95.0);
            let decode_tok_s = 1000.0 / median_tpot.max(1e-6);

            println!(
                "\n[*] Context: {:3} tokens (target: {:3}) | Generated: {:2} tokens",
                actual_prompt_len, target_ctx, gen_tokens
            );
            println!(
                "    Prefill (TTFT) : Median {:7.2} ms | P50 {:7.2} ms | P95 {:7.2} ms | Rate: {:7.1} tok/s",
                median_ttft, p50_ttft, p95_ttft, prefill_tok_s
            );
            println!(
                "    Decode  (TPOT) : Median {:7.2} ms | P50 {:7.2} ms | P95 {:7.2} ms | Rate: {:7.1} tok/s",
                median_tpot, p50_tpot, p95_tpot, decode_tok_s
            );

            samples.push(BenchmarkSample {
                prompt_tokens: actual_prompt_len,
                ttft_ms: median_ttft,
                ttft_p50_ms: p50_ttft,
                ttft_p95_ms: p95_ttft,
                prefill_tokens_per_second: prefill_tok_s,
                tpot_ms: median_tpot,
                tpot_p50_ms: p50_tpot,
                tpot_p95_ms: p95_tpot,
                decode_tokens_per_second: decode_tok_s,
                sampled_token_ids: last_generated_ids,
            });
        }

        println!(
            "\n==========================================================================================\n"
        );

        BenchmarkReport {
            schema_version: 1,
            engine: "Vyom",
            model_name: self.descriptor.model_name.clone(),
            model_family: self.descriptor.family.clone(),
            model_weight_format: "Q4_G64 + BF16 norms/biases",
            model_layers: self.descriptor.layers.len(),
            speculative_decoding_enabled: speculation_enabled,
            measured_at_unix_s: current_timestamp_us() / 1_000_000,
            samples,
        }
    }

    /// Runs direct interactive prompt generation on the GPU, streaming tokens to stdout.
    pub async fn run_direct_generation(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
    ) {
        use std::io::Write;

        println!(
            "\n=========================================================================================="
        );
        println!(" Vyom Interactive Text Generation");
        println!(
            " Model: {} ({} layers)",
            self.descriptor.model_name,
            self.descriptor.layers.len()
        );
        println!(" Prompt: {:?}", prompt);
        println!(
            " Max tokens: {}, Temperature: {:.2}, Top-P: {:.2}",
            max_new_tokens, temperature, top_p
        );
        println!(
            "=========================================================================================="
        );

        let pairs = vec![("user".to_string(), prompt.to_string())];
        let prompt_tokens = match self.tokenizer.encode_chat_messages(&pairs, true) {
            Ok(toks) if !toks.is_empty() => toks,
            _ => self
                .tokenizer
                .encode(prompt, false)
                .unwrap_or_else(|_| vec![1]),
        };

        let prompt_len = prompt_tokens.len();
        println!("Encoded prompt: {} tokens", prompt_len);
        print!("\nResponse: ");
        let _ = std::io::stdout().flush();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let req_id: u64 = rand::random();

        self.scheduler.submit_request(InferenceRequest::new(
            req_id,
            prompt_tokens,
            max_new_tokens,
            self.tokenizer.eos_token_id,
            current_timestamp_us(),
        ));

        let mut active_streams = HashMap::new();
        active_streams.insert(
            req_id,
            ActiveStreamState {
                tx,
                temperature,
                top_p,
                top_k: 50,
                seed: None,
                repetition_penalty: 1.0,
                start_pos: 0,
                json_constraint: None,
            },
        );

        self.reset_spec_telemetry();
        let prefill_start = Instant::now();
        while active_streams.contains_key(&req_id) && !self.scheduler.is_request_decoding(req_id) {
            if !self.step_orca_iteration(&mut active_streams).await {
                break;
            }
        }
        let ttft_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

        let mut generated_ids = Vec::new();
        let mut decoded_prefix_len = 0usize;
        let decode_start = Instant::now();

        if let Ok(tok) = rx.try_recv()
            && tok != self.tokenizer.eos_token_id
        {
            generated_ids.push(tok);
            let full = self
                .tokenizer
                .decode(&generated_ids, true)
                .unwrap_or_default();
            let valid = if full.ends_with('\u{FFFD}') {
                full.trim_end_matches('\u{FFFD}')
            } else {
                &full
            };
            if valid.len() > decoded_prefix_len {
                let safe_idx = if valid.is_char_boundary(decoded_prefix_len) {
                    decoded_prefix_len
                } else {
                    valid
                        .char_indices()
                        .map(|(i, _)| i)
                        .find(|&i| i >= decoded_prefix_len)
                        .unwrap_or(valid.len())
                };
                print!("{}", &valid[safe_idx..]);
                let _ = std::io::stdout().flush();
                decoded_prefix_len = valid.len();
            }
        }

        while active_streams.contains_key(&req_id) {
            if !self.step_orca_iteration(&mut active_streams).await {
                break;
            }
            while let Ok(tok) = rx.try_recv() {
                if tok == self.tokenizer.eos_token_id {
                    break;
                }
                generated_ids.push(tok);
                let full = self
                    .tokenizer
                    .decode(&generated_ids, true)
                    .unwrap_or_default();
                let valid = if full.ends_with('\u{FFFD}') {
                    full.trim_end_matches('\u{FFFD}')
                } else {
                    &full
                };
                if valid.len() > decoded_prefix_len {
                    let safe_idx = if valid.is_char_boundary(decoded_prefix_len) {
                        decoded_prefix_len
                    } else {
                        valid
                            .char_indices()
                            .map(|(i, _)| i)
                            .find(|&i| i >= decoded_prefix_len)
                            .unwrap_or(valid.len())
                    };
                    print!("{}", &valid[safe_idx..]);
                    let _ = std::io::stdout().flush();
                    decoded_prefix_len = valid.len();
                }
            }
        }
        let final_text = self
            .tokenizer
            .decode(&generated_ids, true)
            .unwrap_or_default();
        if final_text.len() > decoded_prefix_len {
            let safe_idx = if final_text.is_char_boundary(decoded_prefix_len) {
                decoded_prefix_len
            } else {
                final_text
                    .char_indices()
                    .map(|(i, _)| i)
                    .find(|&i| i >= decoded_prefix_len)
                    .unwrap_or(final_text.len())
            };
            print!("{}", &final_text[safe_idx..]);
            let _ = std::io::stdout().flush();
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        println!("\n");

        let gen_count = generated_ids.len().max(1);
        let tpot_ms = decode_ms / (gen_count as f64);
        let prefill_tok_s = (prompt_len as f64) / (ttft_ms / 1000.0).max(1e-6);
        let decode_tok_s = 1000.0 / tpot_ms.max(1e-6);

        println!(
            "------------------------------------------------------------------------------------------"
        );
        println!(
            "Prompt Eval : {:4} tokens | TTFT: {:7.2} ms ({:7.1} tok/s)",
            prompt_len, ttft_ms, prefill_tok_s
        );
        println!(
            "Generation  : {:4} tokens | Time: {:7.2} ms ({:7.1} tok/s, {:5.2} ms/tok)",
            gen_count, decode_ms, decode_tok_s, tpot_ms
        );
        if (self.dflash_drafter.is_some()
            || self.prompt_lookup.is_some()
            || self.draft_model.is_some())
            && self.spec_decode_steps > 0
        {
            println!(
                "Speculation : {:.2} tok/step, {:.1}% acceptance ({}/{} drafts, {} spec steps)",
                self.mean_tokens_per_step(),
                self.speculative_acceptance_pct(),
                self.total_accepted,
                self.total_drafted,
                self.spec_steps,
            );
        }
        println!(
            "------------------------------------------------------------------------------------------\n"
        );
    }
}

/// Autonomous Background ORCA Continuous Batching Worker Loop.
pub async fn orca_batch_worker_loop(
    mut runtime: EngineRuntime,
    mut work_rx: mpsc::UnboundedReceiver<EnqueueRequestCmd>,
) {
    let mut active_streams: HashMap<u64, ActiveStreamState> = HashMap::new();
    let eos_id = runtime.tokenizer.eos_token_id;

    loop {
        if active_streams.is_empty() {
            let Some(cmd) = work_rx.recv().await else {
                break;
            };
            runtime.req_start_times.insert(cmd.req_id, Instant::now());
            runtime.scheduler.submit_request(InferenceRequest::new(
                cmd.req_id,
                cmd.prompt_tokens,
                cmd.max_new_tokens,
                eos_id,
                current_timestamp_us(),
            ));
            active_streams.insert(
                cmd.req_id,
                ActiveStreamState {
                    tx: cmd.token_tx,
                    temperature: cmd.temperature,
                    top_p: cmd.top_p,
                    top_k: cmd.top_k,
                    seed: cmd.seed,
                    repetition_penalty: cmd.repetition_penalty,
                    start_pos: 0,
                    json_constraint: cmd.json_constraint,
                },
            );
        }

        while let Ok(cmd) = work_rx.try_recv() {
            runtime.req_start_times.insert(cmd.req_id, Instant::now());
            runtime.scheduler.submit_request(InferenceRequest::new(
                cmd.req_id,
                cmd.prompt_tokens,
                cmd.max_new_tokens,
                eos_id,
                current_timestamp_us(),
            ));
            active_streams.insert(
                cmd.req_id,
                ActiveStreamState {
                    tx: cmd.token_tx,
                    temperature: cmd.temperature,
                    top_p: cmd.top_p,
                    top_k: cmd.top_k,
                    seed: cmd.seed,
                    repetition_penalty: cmd.repetition_penalty,
                    start_pos: 0,
                    json_constraint: cmd.json_constraint,
                },
            );
        }

        runtime.step_orca_iteration(&mut active_streams).await;
        tokio::task::yield_now().await;
    }
}

/// Depth-2 Asynchronous Pipelined Worker Engine.
///
/// Implements the Depth-2 execution model:
/// - Maintains a bounded in-flight depth of 2 operations.
/// - Overlaps decode token readback with subsequent GPU execution dispatches.
/// - Eliminates CPU-GPU synchronization bubbles between tokens.
/// - Guarantees strictly monotonic token ordering.
/// - Flushes in-flight work on EOS or client cancellation.
#[derive(Clone)]
pub struct Depth2PipelinedWorker {
    pub max_pipeline_depth: usize,
    pub compute_latency: Duration,
    pub readback_latency: Duration,
    pub active_in_flight: Arc<AtomicUsize>,
    pub max_concurrency_observed: Arc<AtomicUsize>,
    pub overlap_detected: Arc<AtomicBool>,
    pub tokens_emitted: Arc<AtomicUsize>,
}

impl Depth2PipelinedWorker {
    pub fn new(compute_latency: Duration, readback_latency: Duration) -> Self {
        Self {
            max_pipeline_depth: 2,
            compute_latency,
            readback_latency,
            active_in_flight: Arc::new(AtomicUsize::new(0)),
            max_concurrency_observed: Arc::new(AtomicUsize::new(0)),
            overlap_detected: Arc::new(AtomicBool::new(false)),
            tokens_emitted: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Runs a sequence of token IDs through the Depth-2 async pipeline,
    /// transmitting each ready token to the provided channel.
    pub async fn run_pipelined_generation(
        &self,
        tokens_to_generate: Vec<u32>,
        eos_token_id: u32,
        token_tx: mpsc::UnboundedSender<u32>,
    ) -> Result<usize, String> {
        let total = tokens_to_generate.len();
        if total == 0 {
            return Ok(0);
        }

        let sem = Arc::new(tokio::sync::Semaphore::new(self.max_pipeline_depth));
        let (readback_tx, mut readback_rx) =
            mpsc::channel::<(usize, u32, tokio::sync::OwnedSemaphorePermit)>(
                self.max_pipeline_depth,
            );

        let active_cnt = self.active_in_flight.clone();
        let max_cnt = self.max_concurrency_observed.clone();
        let overlap_flag = self.overlap_detected.clone();
        let compute_dur = self.compute_latency;
        let readback_dur = self.readback_latency;

        let producer = tokio::spawn(async move {
            for (idx, &tok) in tokens_to_generate.iter().enumerate() {
                let permit = match sem.clone().acquire_owned().await {
                    Ok(p) => p,
                    Err(_) => break,
                };

                let current = active_cnt.fetch_add(1, Ordering::SeqCst) + 1;
                let _ = max_cnt.fetch_max(current, Ordering::SeqCst);
                if current >= 2 {
                    overlap_flag.store(true, Ordering::SeqCst);
                }

                if compute_dur > Duration::ZERO {
                    tokio::time::sleep(compute_dur).await;
                }

                if readback_tx.send((idx, tok, permit)).await.is_err() {
                    active_cnt.fetch_sub(1, Ordering::SeqCst);
                    break;
                }
            }
        });

        let mut emitted = 0;
        while let Some((_step_idx, tok, _permit)) = readback_rx.recv().await {
            if readback_dur > Duration::ZERO {
                tokio::time::sleep(readback_dur).await;
            }

            self.active_in_flight.fetch_sub(1, Ordering::SeqCst);

            if tok == eos_token_id {
                break;
            }

            if token_tx.send(tok).is_err() {
                break;
            }

            emitted += 1;
            self.tokens_emitted.fetch_add(1, Ordering::Relaxed);
        }

        readback_rx.close();
        drop(readback_rx);
        let _ = producer.await;
        Ok(emitted)
    }
}
