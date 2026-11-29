//! Offline token estimators with the Python SDK's semantics (`nexura_agents.tokenizers`).

/// Estimates the token count of a text without calling a tokenizer service.
pub trait TokenEstimator: Send + Sync {
    /// Estimated tokens for `text` (0 only for the empty string).
    fn estimate_tokens(&self, text: &str) -> usize;
}

/// Deterministic, language-safe offline estimator: Latin runs `ceil(len / 4)`, punctuation 1,
/// CJK / Indic / Arabic 2 per character, emoji 3 per character. Any non-empty input is at
/// least 1 token. This is the Python `HeuristicTokenEstimator` (the selector default).
#[derive(Debug, Clone, Copy, Default)]
pub struct HeuristicTokenEstimator;

const PUNCTUATION: &str = ".,!?;:\"'()[]{}/\\-_@#%&*+=<>|`~^$";

fn is_python_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

impl TokenEstimator for HeuristicTokenEstimator {
    fn estimate_tokens(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        let mut tokens = 0usize;
        let mut latin = 0usize;
        let flush = |tokens: &mut usize, latin: &mut usize| {
            if *latin > 0 {
                *tokens += (*latin).div_ceil(4).max(1);
                *latin = 0;
            }
        };
        for ch in text.chars() {
            let code = ch as u32;
            let cjk = matches!(code, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x3040..=0x309F | 0x30A0..=0x30FF | 0xAC00..=0xD7AF);
            let indic_arabic = matches!(code, 0x0900..=0x0DFF | 0x0600..=0x06FF);
            let emoji = matches!(code, 0x1F300..=0x1F9FF | 0x2600..=0x27BF);
            if cjk || indic_arabic {
                flush(&mut tokens, &mut latin);
                tokens += 2;
            } else if emoji {
                flush(&mut tokens, &mut latin);
                tokens += 3;
            } else if is_python_space(ch) {
                flush(&mut tokens, &mut latin);
            } else if PUNCTUATION.contains(ch) {
                flush(&mut tokens, &mut latin);
                tokens += 1;
            } else {
                latin += 1;
            }
        }
        flush(&mut tokens, &mut latin);
        tokens.max(1)
    }
}

/// Fast character-ratio estimator (`max(1, int(chars / chars_per_token + 0.9))`).
#[derive(Debug, Clone, Copy)]
pub struct CharacterTokenEstimator {
    chars_per_token: f64,
}

impl CharacterTokenEstimator {
    /// `chars_per_token` is clamped to at least 1.0.
    pub fn new(chars_per_token: f64) -> Self {
        Self { chars_per_token: chars_per_token.max(1.0) }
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
        (((text.chars().count() as f64) / self.chars_per_token + 0.9) as usize).max(1)
    }
}

/// Whitespace word-ratio estimator (`max(1, int(words * tokens_per_word + 0.5))`).
#[derive(Debug, Clone, Copy)]
pub struct WordTokenEstimator {
    tokens_per_word: f64,
}

impl WordTokenEstimator {
    /// `tokens_per_word` is clamped to at least 1.0.
    pub fn new(tokens_per_word: f64) -> Self {
        Self { tokens_per_word: tokens_per_word.max(1.0) }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_counts() {
        let e = HeuristicTokenEstimator;
        assert_eq!(e.estimate_tokens(""), 0);
        assert_eq!(e.estimate_tokens("abcdefgh"), 2);
        assert_eq!(e.estimate_tokens("a"), 1);
        assert_eq!(e.estimate_tokens("hello world"), 4); // hello=2 world=2
        assert_eq!(e.estimate_tokens("a, b"), 3); // a + , + b
        assert_eq!(e.estimate_tokens("你好"), 4);
        assert_eq!(e.estimate_tokens("😀"), 3);
        assert_eq!(e.estimate_tokens("   "), 1);
    }

    #[test]
    fn ratio_estimators() {
        assert_eq!(CharacterTokenEstimator::default().estimate_tokens("abcdefgh"), 2);
        assert_eq!(CharacterTokenEstimator::default().estimate_tokens(""), 0);
        assert_eq!(WordTokenEstimator::default().estimate_tokens("one two three"), 4);
        assert_eq!(WordTokenEstimator::default().estimate_tokens("  "), 0);
    }
}
