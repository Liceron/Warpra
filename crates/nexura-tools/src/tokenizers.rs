//! Offline token estimators (no tokenizer dependency, deterministic).

/// Offline or model-specific token counting.
pub trait TokenEstimator: Send + Sync {
    /// Estimated number of tokens in `text` (0 only for the empty string).
    fn estimate_tokens(&self, text: &str) -> usize;
}

/// Language-safe heuristic over mixed Latin, CJK, Indic, Arabic, punctuation and emoji text:
/// Latin runs cost `ceil(len / 4)` (min 1), punctuation 1, CJK / Indic / Arabic characters 2,
/// emoji 3. Non-empty input always costs at least 1.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeuristicTokenEstimator;

fn is_cjk(c: u32) -> bool {
    (0x4E00..=0x9FFF).contains(&c)
        || (0x3400..=0x4DBF).contains(&c)
        || (0x20000..=0x2A6DF).contains(&c)
        || (0x3040..=0x309F).contains(&c)
        || (0x30A0..=0x30FF).contains(&c)
        || (0xAC00..=0xD7AF).contains(&c)
}

fn is_emoji(c: u32) -> bool {
    (0x1F300..=0x1F9FF).contains(&c) || (0x1F600..=0x1F64F).contains(&c) || (0x2600..=0x27BF).contains(&c)
}

impl TokenEstimator for HeuristicTokenEstimator {
    fn estimate_tokens(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        let mut tokens = 0usize;
        let mut run = 0usize;
        let flush = |tokens: &mut usize, run: &mut usize| {
            if *run > 0 {
                *tokens += (*run).div_ceil(4).max(1);
                *run = 0;
            }
        };
        for ch in text.chars() {
            let code = ch as u32;
            if is_cjk(code) || (0x0900..=0x0DFF).contains(&code) || (0x0600..=0x06FF).contains(&code) {
                flush(&mut tokens, &mut run);
                tokens += 2;
            } else if is_emoji(code) {
                flush(&mut tokens, &mut run);
                tokens += 3;
            } else if ch.is_whitespace() {
                flush(&mut tokens, &mut run);
            } else if ".,!?;:\"'()[]{}/\\-_@#%&*+=<>|`~^$".contains(ch) {
                flush(&mut tokens, &mut run);
                tokens += 1;
            } else {
                run += 1;
            }
        }
        flush(&mut tokens, &mut run);
        tokens.max(1)
    }
}

/// Character-ratio estimator.
#[derive(Debug, Clone, Copy)]
pub struct CharacterTokenEstimator {
    chars_per_token: f64,
}

impl CharacterTokenEstimator {
    /// `chars_per_token` is clamped to at least 1.0.
    pub fn new(chars_per_token: f64) -> Self {
        Self { chars_per_token: if chars_per_token.is_finite() { chars_per_token.max(1.0) } else { 4.0 } }
    }
}

impl Default for CharacterTokenEstimator {
    fn default() -> Self {
        Self::new(4.0)
    }
}

impl TokenEstimator for CharacterTokenEstimator {
    fn estimate_tokens(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        (((text.chars().count() as f64 / self.chars_per_token) + 0.9) as usize).max(1)
    }
}

/// Whitespace word-ratio estimator.
#[derive(Debug, Clone, Copy)]
pub struct WordTokenEstimator {
    tokens_per_word: f64,
}

impl WordTokenEstimator {
    /// `tokens_per_word` is clamped to at least 1.0.
    pub fn new(tokens_per_word: f64) -> Self {
        Self { tokens_per_word: if tokens_per_word.is_finite() { tokens_per_word.max(1.0) } else { 1.33 } }
    }
}

impl Default for WordTokenEstimator {
    fn default() -> Self {
        Self::new(1.33)
    }
}

impl TokenEstimator for WordTokenEstimator {
    fn estimate_tokens(&self, text: &str) -> usize {
        let words = text.split_whitespace().count();
        if words == 0 {
            return 0;
        }
        (((words as f64) * self.tokens_per_word + 0.5) as usize).max(1)
    }
}

/// The default estimator ([`HeuristicTokenEstimator`]).
pub fn default_token_estimator() -> HeuristicTokenEstimator {
    HeuristicTokenEstimator
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic() {
        let h = HeuristicTokenEstimator;
        assert_eq!(h.estimate_tokens(""), 0);
        assert_eq!(h.estimate_tokens("a"), 1);
        assert_eq!(h.estimate_tokens("abcdefgh"), 2);
        assert_eq!(h.estimate_tokens("abcdefghi"), 3);
        assert_eq!(h.estimate_tokens("hello world"), 4); // 5 -> 2, 5 -> 2
        assert_eq!(h.estimate_tokens("a.b"), 3); // 1 + punct 1 + 1
        assert_eq!(h.estimate_tokens("你好"), 4);
        assert_eq!(h.estimate_tokens("नमस्ते"), 12);
        assert_eq!(h.estimate_tokens("مرحبا"), 10);
        assert_eq!(h.estimate_tokens("hi 😀"), 4);
        assert_eq!(h.estimate_tokens("   "), 1, "non-empty input is never free");
        assert_eq!(h.estimate_tokens("abcd你好efgh"), 1 + 4 + 1);
    }

    #[test]
    fn character_and_word() {
        let c = CharacterTokenEstimator::default();
        assert_eq!(c.estimate_tokens(""), 0);
        assert_eq!(c.estimate_tokens("a"), 1);
        assert_eq!(c.estimate_tokens("abcd"), 1);
        assert_eq!(c.estimate_tokens("abcde"), 2);
        assert_eq!(CharacterTokenEstimator::new(0.1).estimate_tokens("abcd"), 4, "ratio clamped to 1");
        assert_eq!(CharacterTokenEstimator::new(f64::NAN).estimate_tokens("abcdefgh"), 2);
        let w = WordTokenEstimator::default();
        assert_eq!(w.estimate_tokens("   "), 0);
        assert_eq!(w.estimate_tokens("one"), 1);
        assert_eq!(w.estimate_tokens("one two three four"), 5); // 4 * 1.33 + .5 = 5.82
        assert_eq!(WordTokenEstimator::new(0.5).estimate_tokens("a b"), 2);
        let boxed: Box<dyn TokenEstimator> = Box::new(default_token_estimator());
        assert_eq!(boxed.estimate_tokens("x"), 1);
    }
}
