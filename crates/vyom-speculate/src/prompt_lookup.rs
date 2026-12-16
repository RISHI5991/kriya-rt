//! Zero-Parameter Prompt-Lookup (N-gram) Speculative Decoding Drafter.
//!
//! Matches recent suffix n-grams against the prompt and previously generated tokens
//! to propose multi-token draft continuations in microseconds with zero extra VRAM
//! and zero trained draft-head weights.

/// Configuration and matcher for n-gram prompt-lookup speculative drafting.
#[derive(Debug, Clone, Copy)]
pub struct PromptLookupDrafter {
    pub min_ngram: usize,
    pub max_ngram: usize,
    pub max_draft_len: usize,
}

impl Default for PromptLookupDrafter {
    fn default() -> Self {
        Self {
            min_ngram: 2,
            max_ngram: 4,
            max_draft_len: 5,
        }
    }
}

impl PromptLookupDrafter {
    pub fn new(min_ngram: usize, max_ngram: usize, max_draft_len: usize) -> Self {
        Self {
            min_ngram: min_ngram.max(1),
            max_ngram: max_ngram.max(min_ngram.max(1)),
            max_draft_len: max_draft_len.max(1),
        }
    }

    /// Searches `context_tokens` backwards for the longest matching suffix n-gram
    /// (`max_ngram` down to `min_ngram`) and returns up to `max_draft_len` continuation tokens.
    pub fn draft_from_context(&self, context_tokens: &[u32]) -> Vec<u32> {
        let len = context_tokens.len();
        let upper_n = self.max_ngram.min(len.saturating_sub(1));
        if upper_n < self.min_ngram {
            return Vec::new();
        }

        for n in (self.min_ngram..=upper_n).rev() {
            let suffix = &context_tokens[len - n..len];
            // Search backwards for the most recent match strictly before the current suffix
            let search_end = len - n;
            for start in (0..search_end).rev() {
                if &context_tokens[start..start + n] == suffix {
                    let cont_start = start + n;
                    let cont_end = (cont_start + self.max_draft_len).min(len);
                    if cont_start < cont_end {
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
        let ctx = vec![10, 20, 30, 40, 50, 60, 70, 10, 20, 30];
        let draft = drafter.draft_from_context(&ctx);
        assert_eq!(draft, vec![40, 50, 60, 70, 10]);
    }

    #[test]
    fn test_prompt_lookup_returns_empty_when_no_match() {
        let drafter = PromptLookupDrafter::default();
        let ctx = vec![1, 2, 3, 4, 5, 6];
        assert!(drafter.draft_from_context(&ctx).is_empty());
    }
}
