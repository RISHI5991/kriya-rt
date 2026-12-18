//! Zero-Parameter Prompt-Lookup (N-gram) Speculative Decoding Drafter.
//!
//! Maintains an incremental rolling-hash n-gram index (`6, 4, 3, 2`-grams) per
//! request to propose multi-token continuations in O(1) per appended token with
//! zero extra GPU VRAM and adaptive cooldown on non-repetitive text.

use std::collections::HashMap;

const SUPPORTED_NGRAMS: [usize; 4] = [6, 4, 3, 2];
const COOLDOWN_MISS_THRESHOLD: u32 = 2;
const COOLDOWN_SKIP_STEPS: u32 = 3;

#[inline]
fn hash_ngram(tokens: &[u32]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (tokens.len() as u64);
    for &t in tokens {
        let mut x = (t as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h = h.rotate_left(13) ^ x;
    }
    h ^ (h >> 31)
}

/// Per-request O(1) incremental hash index and adaptive cooldown state.
#[derive(Debug, Clone, Default)]
pub struct PromptLookupState {
    tables: [HashMap<u64, u32>; 4],
    indexed_context_len: usize,
    consecutive_zero_accepts: u32,
    cooldown_remaining: u32,
    pub spec_attempts: u64,
    pub total_drafted: u64,
    pub total_accepted: u64,
}

impl PromptLookupState {
    /// Incrementally indexes all n-grams `[6, 4, 3, 2]` whose start position `start`
    /// satisfies `start + n + min_draft_len <= context_tokens.len()`.
    pub fn sync(&mut self, context_tokens: &[u32], min_draft_len: usize) {
        let min_draft = min_draft_len.max(1);
        let len = context_tokens.len();
        if len < self.indexed_context_len {
            for tbl in &mut self.tables {
                tbl.clear();
            }
            self.indexed_context_len = 0;
        }

        let prev_ready_end = self.indexed_context_len.saturating_sub(min_draft);
        let new_ready_end = len.saturating_sub(min_draft);
        if new_ready_end > prev_ready_end {
            for end in (prev_ready_end + 1)..=new_ready_end {
                for (tbl_idx, &n) in SUPPORTED_NGRAMS.iter().enumerate() {
                    if end >= n {
                        let start = end - n;
                        let key = hash_ngram(&context_tokens[start..end]);
                        self.tables[tbl_idx].insert(key, start as u32);
                    }
                }
            }
        }
        self.indexed_context_len = len;
    }

    #[inline]
    pub fn is_in_cooldown(&self) -> bool {
        self.cooldown_remaining > 0
    }

    /// Records the outcome of a verified speculative draft (`drafted > 0`), triggering
    /// a 3-step cooldown after 2 consecutive zero-acceptance drafts.
    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        self.spec_attempts += 1;
        self.total_drafted += drafted as u64;
        self.total_accepted += accepted as u64;
        if accepted == 0 {
            self.consecutive_zero_accepts += 1;
            if self.consecutive_zero_accepts >= COOLDOWN_MISS_THRESHOLD {
                self.cooldown_remaining = COOLDOWN_SKIP_STEPS;
                self.consecutive_zero_accepts = 0;
            }
        } else {
            self.consecutive_zero_accepts = 0;
        }
    }
}

/// Configuration and matcher for n-gram prompt-lookup speculative drafting.
#[derive(Debug, Clone, Copy)]
pub struct PromptLookupDrafter {
    pub min_ngram: usize,
    pub max_ngram: usize,
    pub max_draft_len: usize,
    pub min_draft_len: usize,
}

impl Default for PromptLookupDrafter {
    fn default() -> Self {
        Self {
            min_ngram: 2,
            max_ngram: 6,
            max_draft_len: 7,
            min_draft_len: 3,
        }
    }
}

impl PromptLookupDrafter {
    pub fn new(min_ngram: usize, max_ngram: usize, max_draft_len: usize) -> Self {
        let min_n = min_ngram.max(1);
        Self {
            min_ngram: min_n,
            max_ngram: max_ngram.max(min_n),
            max_draft_len: max_draft_len.max(1),
            min_draft_len: 1,
        }
    }

    pub fn with_min_draft_len(mut self, min_draft_len: usize) -> Self {
        self.min_draft_len = min_draft_len.max(1);
        self
    }

    /// Incrementally updates `state` and proposes up to `max_len.min(self.max_draft_len)`
    /// continuation tokens in O(1), enforcing `min_draft_len` and adaptive cooldown.
    pub fn sync_and_draft_with_limit(
        &self,
        state: &mut PromptLookupState,
        context_tokens: &[u32],
        max_len: usize,
    ) -> Vec<u32> {
        state.sync(context_tokens, self.min_draft_len);

        if state.cooldown_remaining > 0 {
            state.cooldown_remaining -= 1;
            return Vec::new();
        }

        let effective_max = self.max_draft_len.min(max_len);
        let len = context_tokens.len();
        if effective_max < self.min_draft_len || len < self.min_ngram + self.min_draft_len {
            return Vec::new();
        }

        for (tbl_idx, &n) in SUPPORTED_NGRAMS.iter().enumerate() {
            if n < self.min_ngram || n > self.max_ngram || len <= n + self.min_draft_len {
                continue;
            }
            let suffix = &context_tokens[len - n..len];
            let key = hash_ngram(suffix);
            if let Some(&start_u32) = state.tables[tbl_idx].get(&key) {
                let start = start_u32 as usize;
                let cont_start = start + n;
                if cont_start >= len || cont_start + self.min_draft_len > len {
                    continue;
                }
                if &context_tokens[start..cont_start] == suffix {
                    let cont_end = (cont_start + effective_max).min(len);
                    return context_tokens[cont_start..cont_end].to_vec();
                }
            }
        }

        Vec::new()
    }

    /// Stateless O(1)-indexed suffix match helper (builds a temporary index when no
    /// persistent `PromptLookupState` is maintained).
    pub fn draft_from_context(&self, context_tokens: &[u32]) -> Vec<u32> {
        let mut state = PromptLookupState::default();
        let indexed =
            self.sync_and_draft_with_limit(&mut state, context_tokens, self.max_draft_len);
        if !indexed.is_empty()
            || SUPPORTED_NGRAMS
                .iter()
                .all(|&n| n < self.min_ngram || n > self.max_ngram)
        {
            return indexed;
        }

        let len = context_tokens.len();
        let upper_n = self.max_ngram.min(len.saturating_sub(1));
        if upper_n < self.min_ngram || len < self.min_draft_len {
            return Vec::new();
        }
        for n in (self.min_ngram..=upper_n).rev() {
            let suffix = &context_tokens[len - n..len];
            let max_start = len.saturating_sub(n + self.min_draft_len);
            for start in (0..=max_start).rev() {
                let cont_start = start + n;
                if cont_start < len && &context_tokens[start..cont_start] == suffix {
                    let cont_end = (cont_start + self.max_draft_len).min(len);
                    if cont_end - cont_start >= self.min_draft_len {
                        return context_tokens[cont_start..cont_end].to_vec();
                    }
                }
            }
        }

        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prompt_lookup_finds_longest_recent_ngram() {
        let drafter = PromptLookupDrafter::default();
        assert_eq!(drafter.max_draft_len, 7);
        assert_eq!(drafter.min_draft_len, 3);
        let ctx = vec![10, 20, 30, 40, 50, 60, 70, 10, 20, 30];
        let draft = drafter.draft_from_context(&ctx);
        assert_eq!(draft, vec![40, 50, 60, 70, 10, 20, 30]);
    }

    #[test]
    fn test_prompt_lookup_enforces_min_draft_len_and_cutoffs() {
        let drafter = PromptLookupDrafter::default();
        let mut state = PromptLookupState::default();
        // Continuation after [30, 40] at start=2 has only 2 tokens ([30, 40]), < min_draft_len=3.
        let ctx_short = vec![10, 20, 30, 40, 30, 40];
        assert!(
            drafter
                .sync_and_draft_with_limit(&mut state, &ctx_short, 7)
                .is_empty()
        );
        // Once [10, 20, 30, 40] occurs strictly with >= 3 trailing tokens ([50, 10, 20]),
        // matching suffix [10, 20] at start=0 yields exact 3-token continuation [30, 40, 50].
        let mut state_ok = PromptLookupState::default();
        let ctx_ok = vec![10, 20, 30, 40, 50, 10, 20];
        assert_eq!(
            drafter.sync_and_draft_with_limit(&mut state_ok, &ctx_ok, 7),
            vec![30, 40, 50, 10, 20]
        );
        // Respects max_len < min_draft_len clamp near max_new_tokens.
        assert!(
            drafter
                .sync_and_draft_with_limit(&mut state_ok, &ctx_ok, 2)
                .is_empty()
        );
    }

    #[test]
    fn test_prompt_lookup_incremental_updates_and_cooldown() {
        let drafter = PromptLookupDrafter::default();
        let mut state = PromptLookupState::default();
        let mut ctx = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert!(
            drafter
                .sync_and_draft_with_limit(&mut state, &ctx, 7)
                .is_empty()
        );

        // Append matching 4-gram incrementally
        ctx.extend_from_slice(&[1, 2, 3, 4]);
        let draft = drafter.sync_and_draft_with_limit(&mut state, &ctx, 7);
        assert_eq!(draft, vec![5, 6, 7, 8, 9, 10, 1]);

        // Two consecutive zero-acceptance drafts trigger 3-step cooldown
        state.record_outcome(draft.len(), 0);
        assert!(!state.is_in_cooldown());
        state.record_outcome(draft.len(), 0);
        assert!(state.is_in_cooldown());

        // Still indexes new tokens during cooldown, skips drafting for 3 calls, then probes again
        ctx.extend_from_slice(&[2, 3, 4]);
        for _ in 0..3 {
            assert!(
                drafter
                    .sync_and_draft_with_limit(&mut state, &ctx, 7)
                    .is_empty()
            );
        }
        assert!(!state.is_in_cooldown());
        // Now 6-gram [1, 2, 3, 4] or [2, 3, 4] matches incrementally updated table!
        let resumed = drafter.sync_and_draft_with_limit(&mut state, &ctx, 7);
        assert!(!resumed.is_empty());
    }

    #[test]
    fn test_prompt_lookup_returns_empty_when_no_match() {
        let drafter = PromptLookupDrafter::default();
        let ctx = vec![1, 2, 3, 4, 5, 6];
        assert!(drafter.draft_from_context(&ctx).is_empty());
    }
}
