//! Telemetry, metrics tracking, and timestamps for Vyom Server.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Returns the current Unix epoch timestamp in microseconds.
pub fn current_timestamp_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_micros() as u64
}

/// Live telemetry & admission metrics for the inference server.
#[derive(Debug)]
pub struct ServerMetrics {
    pub start_time: Instant,
    pub active_requests: AtomicUsize,
    pub total_requests: AtomicU64,
    pub total_tokens_emitted: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub rejected_requests: AtomicU64,
    pub pipeline_depth2_active: AtomicBool,
    pub radix_prefix_hits_tokens: AtomicU64,
    pub radix_prefix_total_prompt_tokens: AtomicU64,
    pub ssd_cache_hit_blocks: AtomicU64,
    pub last_decode_tok_s_bits: AtomicU64,
    pub last_ttft_ms_bits: AtomicU64,
    pub spec_acceptance_rate_bits: AtomicU64,
    pub spec_mean_tokens_per_step_bits: AtomicU64,
    pub memory_weights_bytes: AtomicU64,
    pub memory_draft_bytes: AtomicU64,
    pub memory_scratch_bytes: AtomicU64,
    pub memory_kv_bytes: AtomicU64,
    pub memory_working_set_bytes: AtomicU64,
    pub kv_quant_int8: AtomicBool,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            start_time: Instant::now(),
            active_requests: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            total_tokens_emitted: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            rejected_requests: AtomicU64::new(0),
            pipeline_depth2_active: AtomicBool::new(true),
            radix_prefix_hits_tokens: AtomicU64::new(0),
            radix_prefix_total_prompt_tokens: AtomicU64::new(0),
            ssd_cache_hit_blocks: AtomicU64::new(0),
            last_decode_tok_s_bits: AtomicU64::new(0.0f64.to_bits()),
            last_ttft_ms_bits: AtomicU64::new(0.0f64.to_bits()),
            spec_acceptance_rate_bits: AtomicU64::new(0.0f64.to_bits()),
            spec_mean_tokens_per_step_bits: AtomicU64::new(0.0f64.to_bits()),
            memory_weights_bytes: AtomicU64::new(0),
            memory_draft_bytes: AtomicU64::new(0),
            memory_scratch_bytes: AtomicU64::new(0),
            memory_kv_bytes: AtomicU64::new(0),
            memory_working_set_bytes: AtomicU64::new(0),
            kv_quant_int8: AtomicBool::new(false),
        }
    }
}

impl ServerMetrics {
    #[inline]
    pub fn set_f64(slot: &AtomicU64, value: f64) {
        let clamped = if value.is_finite() && value >= 0.0 {
            value
        } else {
            0.0
        };
        slot.store(clamped.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn get_f64(slot: &AtomicU64) -> f64 {
        let val = f64::from_bits(slot.load(Ordering::Relaxed));
        if val.is_finite() { val } else { 0.0 }
    }

    /// Populates static unified-memory budget telemetry from `MemoryBudgetPlan`.
    pub fn set_memory_budget(
        &self,
        weights_bytes: u64,
        draft_bytes: u64,
        scratch_bytes: u64,
        kv_bytes: u64,
        working_set_bytes: u64,
        kv_quant_int8: bool,
    ) {
        self.memory_weights_bytes
            .store(weights_bytes, Ordering::Relaxed);
        self.memory_draft_bytes
            .store(draft_bytes, Ordering::Relaxed);
        self.memory_scratch_bytes
            .store(scratch_bytes, Ordering::Relaxed);
        self.memory_kv_bytes.store(kv_bytes, Ordering::Relaxed);
        self.memory_working_set_bytes
            .store(working_set_bytes, Ordering::Relaxed);
        self.kv_quant_int8.store(kv_quant_int8, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_ttft_ms(&self, ttft_ms: f64) {
        Self::set_f64(&self.last_ttft_ms_bits, ttft_ms);
    }

    #[inline]
    pub fn record_decode_tok_s(&self, tok_s: f64) {
        if !tok_s.is_finite() || tok_s <= 0.0 {
            return;
        }
        let prev = Self::get_f64(&self.last_decode_tok_s_bits);
        let next = if prev > 0.0 {
            0.35 * tok_s + 0.65 * prev
        } else {
            tok_s
        };
        Self::set_f64(&self.last_decode_tok_s_bits, next);
    }

    #[inline]
    pub fn record_spec_stats(&self, acceptance_rate: f64, mean_tokens_per_step: f64) {
        Self::set_f64(&self.spec_acceptance_rate_bits, acceptance_rate);
        Self::set_f64(&self.spec_mean_tokens_per_step_bits, mean_tokens_per_step);
    }
}
