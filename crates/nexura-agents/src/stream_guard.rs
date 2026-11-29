//! How streamed reply text meets output guardrails (`AgentBuilder::stream_guard`).
//!
//! With streaming on, the runner emits `text_delta` events while the model writes. When the
//! active agent has output guardrails (its own, or guardrails its hooks contribute: an inherited
//! or process-default policy) unchecked text must not reach the consumer. The modes:
//!
//! * [`StreamGuardMode::Auto`] (default): `hold` when there are output guardrails, otherwise the
//!   text streams as it is generated. When every output guardrail reports
//!   [`Guardrail::chunk_safe`](crate::Guardrail::chunk_safe) (a policy whose reply rules are all
//!   regex scrubs) the reply is checked in windows (`chunked`).
//! * [`StreamGuardMode::Hold`]: no `text_delta` for the reply; the checked text arrives in
//!   `final_output` after every output guardrail passed (rewrites applied).
//! * [`StreamGuardMode::Chunked`]: opt-in. The raw reply is checked in windows of `chunk_chars`
//!   new characters by every output guardrail; checked text is shown only after it passed
//!   (rewritten when a guardrail rewrote it, with `checked: true` on the event). The raw end of
//!   each window (at least `overlap_chars` visible characters, and everything from the first
//!   change a rewrite made near the end) is held back and checked again, raw, with the next
//!   window, so a value that spans two windows is always seen whole. The whole raw answer is
//!   checked again at the end; the rest is shown only after that, and a final check that changes
//!   text that was already shown fails closed. After `max_windows` windows the rest of the turn
//!   is held until that final check. Agents with an output schema use `hold`.
//! * [`StreamGuardMode::Passthrough`]: show the text, then check the final answer. Only for an
//!   agent's own guardrails: guardrails contributed by hooks (a policy) always hold, and a
//!   guardrail that [`no_passthrough`](crate::Guardrail::no_passthrough) refuses it.
//!
//! A trip emits `guardrail_decision`, `guardrail_tripped` (no content, with the turn's
//! `stream_guard` mode and whether checked text was already `shown`) and `run_failed`; the blocked
//! window is never shown.
//!
//! All offsets here are character (Unicode scalar) offsets, like the Python SDK's string indices.

use nexura_core::{NexuraError, Result};
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

/// The smallest `overlap_chars` accepted: a card number, an IBAN or a short API key fits.
pub const MIN_OVERLAP_CHARS: usize = 32;

/// How reply text is streamed past output guardrails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamGuardMode {
    /// `hold` with output guardrails (`chunked` when all are chunk safe), else stream as written.
    #[default]
    Auto,
    /// Never show unchecked text; the checked answer arrives in `final_output`.
    Hold,
    /// Check the raw text in overlapping windows and show it as it passes.
    Chunked,
    /// Show the text, then check the final answer.
    Passthrough,
}

impl StreamGuardMode {
    /// The wire name (`auto`, `hold`, `chunked`, `passthrough`).
    pub fn as_str(&self) -> &'static str {
        match self {
            StreamGuardMode::Auto => "auto",
            StreamGuardMode::Hold => "hold",
            StreamGuardMode::Chunked => "chunked",
            StreamGuardMode::Passthrough => "passthrough",
        }
    }
}

impl std::str::FromStr for StreamGuardMode {
    type Err = NexuraError;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "hold" => Ok(Self::Hold),
            "chunked" => Ok(Self::Chunked),
            "passthrough" => Ok(Self::Passthrough),
            other => Err(NexuraError::Validation(format!("stream_guard mode must be one of auto, hold, chunked, passthrough, got '{other}'."))),
        }
    }
}

/// The mode a streamed model turn actually uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnMode {
    /// No `text_delta` for the reply.
    Hold,
    /// Checked windows.
    Chunked,
    /// Text streams as written.
    Passthrough,
}

impl TurnMode {
    /// The wire name used in events.
    pub fn as_str(&self) -> &'static str {
        match self {
            TurnMode::Hold => "hold",
            TurnMode::Chunked => "chunked",
            TurnMode::Passthrough => "passthrough",
        }
    }
}

/// Streaming settings for an agent with output guardrails (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct StreamGuard {
    /// The mode.
    pub mode: StreamGuardMode,
    /// New characters per checked window (`chunked`).
    pub chunk_chars: usize,
    /// Visible characters (after NFKC, without invisible characters) held back from each window
    /// and checked again with the next one; at least [`MIN_OVERLAP_CHARS`]. Make it at least as
    /// long as the longest value a guardrail must see whole.
    pub overlap_chars: usize,
    /// Window checks per model turn; after that the rest of the turn is held until the check of
    /// the whole answer, so guardrail calls stay bounded.
    pub max_windows: usize,
}

impl Default for StreamGuard {
    fn default() -> Self {
        Self { mode: StreamGuardMode::Auto, chunk_chars: 400, overlap_chars: 120, max_windows: 64 }
    }
}

impl From<StreamGuardMode> for StreamGuard {
    fn from(mode: StreamGuardMode) -> Self {
        Self { mode, ..Self::default() }
    }
}

impl StreamGuard {
    /// Defaults with the given mode.
    pub fn new(mode: StreamGuardMode) -> Self {
        mode.into()
    }
    /// New characters per window.
    pub fn chunk_chars(mut self, n: usize) -> Self {
        self.chunk_chars = n;
        self
    }
    /// Held-back visible characters.
    pub fn overlap_chars(mut self, n: usize) -> Self {
        self.overlap_chars = n;
        self
    }
    /// Window checks per turn.
    pub fn max_windows(mut self, n: usize) -> Self {
        self.max_windows = n;
        self
    }
    /// Check the numeric limits (`chunk_chars >= 1`, `overlap_chars >= 32`, `max_windows >= 1`).
    pub fn validate(&self) -> Result<()> {
        for (name, value, low) in [("chunk_chars", self.chunk_chars, 1), ("overlap_chars", self.overlap_chars, MIN_OVERLAP_CHARS), ("max_windows", self.max_windows, 1)] {
            if value < low {
                return Err(NexuraError::Validation(format!("{name} must be an integer >= {low}, got {value}.")));
            }
        }
        Ok(())
    }
}

/// The mode a model turn uses. No output guardrails: text streams as written.
///
/// `chunk_safe`: every output guardrail may run on windows; `auto` then checks text in windows
/// instead of holding it.
pub fn resolve_mode(guard: &StreamGuard, has_checks: bool, from_hooks: bool, typed: bool, chunk_safe: bool) -> TurnMode {
    if !has_checks {
        return TurnMode::Passthrough;
    }
    match guard.mode {
        // an agent may opt its own guardrails out; a policy's guardrails always hold
        StreamGuardMode::Passthrough => {
            if from_hooks {
                TurnMode::Hold
            } else {
                TurnMode::Passthrough
            }
        }
        StreamGuardMode::Chunked => {
            if typed {
                TurnMode::Hold
            } else {
                TurnMode::Chunked
            }
        }
        StreamGuardMode::Auto if chunk_safe => {
            if typed {
                TurnMode::Hold
            } else {
                TurnMode::Chunked
            }
        }
        _ => TurnMode::Hold,
    }
}

fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn no_width(c: char) -> bool {
    matches!(
        c.general_category(),
        GeneralCategory::Format | GeneralCategory::NonspacingMark | GeneralCategory::EnclosingMark | GeneralCategory::Control | GeneralCategory::PrivateUse | GeneralCategory::Surrogate
    )
}

/// How many visible characters `c` adds after NFKC folding; a whitespace run counts once
/// (`previous` is the character after it, scanning from the end).
fn weight(c: char, previous: Option<char>) -> usize {
    if py_isspace(c) {
        return if previous.is_some_and(py_isspace) { 0 } else { 1 };
    }
    if no_width(c) {
        return 0;
    }
    std::iter::once(c).nfkc().count().max(1)
}

/// Visible characters in `text` after NFKC, without invisible or zero-width characters and with
/// each whitespace run counted once (how the hold-back is measured).
pub fn visible_length(text: &str) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let mut total = 0;
    let mut after: Option<char> = None;
    for &c in chars.iter().rev() {
        total += weight(c, after);
        after = Some(c);
    }
    total
}

/// How many raw characters at the end of `text` hold `visible` visible characters.
fn tail_for(text: &[char], visible: usize) -> usize {
    if visible == 0 {
        return 0;
    }
    let mut seen = 0;
    let mut after: Option<char> = None;
    for i in (0..text.len()).rev() {
        seen += weight(text[i], after);
        after = Some(text[i]);
        if seen >= visible {
            // keep invisible characters right before the held part with it
            let mut j = i;
            while j > 0 && weight(text[j - 1], Some(text[j])) == 0 && !py_isspace(text[j - 1]) {
                j -= 1;
            }
            return text.len() - j;
        }
    }
    text.len()
}

fn common_prefix(a: &[char], b: &[char]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn common_suffix(a: &[char], b: &[char]) -> usize {
    a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x == y).count()
}

/// The raw reply text of one model turn and how much of it is shown (`hold` / `chunked`).
///
/// `raw` is everything the model wrote. `raw[..done]` is covered by `shown` (checked text,
/// possibly rewritten); `raw[done..]` is not shown yet and is always checked raw. `checked_to` is
/// how far windows have reached.
#[derive(Debug, Clone)]
pub struct TextGate {
    chunked: bool,
    guard: StreamGuard,
    raw: Vec<char>,
    done: usize,
    checked_to: usize,
    windows: usize,
    shown: Vec<String>,
}

impl TextGate {
    /// A gate for a `hold` (`chunked = false`) or `chunked` turn.
    pub fn new(chunked: bool, guard: StreamGuard) -> Self {
        Self { chunked, guard, raw: Vec::new(), done: 0, checked_to: 0, windows: 0, shown: Vec::new() }
    }
    /// True for a chunked gate.
    pub fn is_chunked(&self) -> bool {
        self.chunked
    }
    /// The turn produced reply text (shown or not).
    pub fn held(&self) -> bool {
        !self.raw.is_empty()
    }
    /// No more window checks this turn (`max_windows`): the rest is held.
    pub fn exhausted(&self) -> bool {
        self.windows >= self.guard.max_windows
    }
    /// Everything the model wrote so far.
    pub fn raw_text(&self) -> String {
        self.raw.iter().collect()
    }
    /// The raw text between two character offsets.
    pub fn raw_slice(&self, start: usize, end: usize) -> String {
        self.raw[start.min(self.raw.len())..end.min(self.raw.len())].iter().collect()
    }
    /// Everything shown so far.
    pub fn shown_text(&self) -> String {
        self.shown.concat()
    }
    /// How far the raw text is covered by shown text (character offset).
    pub fn done(&self) -> usize {
        self.done
    }
    /// Append streamed text.
    pub fn add(&mut self, text: &str) {
        self.raw.extend(text.chars());
    }
    /// `(start, end)` raw offsets of the next window to check: the held-back raw text plus
    /// `chunk_chars` new characters, once that many arrived.
    pub fn next_window(&self) -> Option<(usize, usize)> {
        if !self.chunked || self.exhausted() {
            return None;
        }
        if self.raw.len() - self.checked_to < self.guard.chunk_chars {
            return None;
        }
        Some((self.done, self.checked_to + self.guard.chunk_chars))
    }
    /// `checked` is what the guardrails made of `raw[start..end]`; returns the text to show now.
    ///
    /// The end of the window is held back raw: at least `overlap_chars` visible characters, and,
    /// when a rewrite changed anything there (a match cut by the window end), everything from the
    /// window's first change on. Only text before the held part is shown.
    pub fn accept(&mut self, start: usize, end: usize, checked: &str) -> String {
        let window: Vec<char> = self.raw[start..end].to_vec();
        let checked_chars: Vec<char> = checked.chars().collect();
        self.windows += 1;
        self.checked_to = end;
        let hold = tail_for(&window, self.guard.overlap_chars);
        let same_end = common_suffix(&window, &checked_chars);
        let (show, cut): (String, usize) = if same_end >= hold {
            // the held part is unchanged: show the checked text before it
            (checked_chars[..checked_chars.len() - hold].iter().collect(), window.len() - hold)
        } else {
            // a rewrite reached into the held part: show only unchanged raw text before the first
            // change, and check the rest again with the next window
            let cut = common_prefix(&window, &checked_chars).min(window.len() - hold);
            (window[..cut].iter().collect(), cut)
        };
        self.done = start + cut;
        if !show.is_empty() {
            self.shown.push(show.clone());
        }
        show
    }
    /// Record the rest shown after the whole raw text passed (`checked_text` must start with
    /// what was shown); returns the new text, or `None` when `checked_text` changes shown text.
    pub fn show_rest(&mut self, checked_text: &str) -> Option<String> {
        let shown = self.shown_text();
        let rest = checked_text.strip_prefix(shown.as_str())?.to_string();
        self.shown.push(rest.clone());
        self.done = self.raw.len();
        Some(rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard(mode: StreamGuardMode) -> StreamGuard {
        StreamGuard::new(mode)
    }

    #[test]
    fn mode_resolution_table() {
        let g = |m| guard(m);
        // no checks: stream as before, whatever the mode
        assert_eq!(resolve_mode(&g(StreamGuardMode::Hold), false, false, false, false), TurnMode::Passthrough);
        // auto holds, or chunks when every guardrail is chunk safe
        assert_eq!(resolve_mode(&g(StreamGuardMode::Auto), true, false, false, false), TurnMode::Hold);
        assert_eq!(resolve_mode(&g(StreamGuardMode::Auto), true, false, false, true), TurnMode::Chunked);
        assert_eq!(resolve_mode(&g(StreamGuardMode::Auto), true, false, true, true), TurnMode::Hold);
        assert_eq!(resolve_mode(&g(StreamGuardMode::Chunked), true, false, false, false), TurnMode::Chunked);
        assert_eq!(resolve_mode(&g(StreamGuardMode::Chunked), true, true, true, false), TurnMode::Hold);
        // passthrough is only for the agent's own guardrails
        assert_eq!(resolve_mode(&g(StreamGuardMode::Passthrough), true, false, false, false), TurnMode::Passthrough);
        assert_eq!(resolve_mode(&g(StreamGuardMode::Passthrough), true, true, false, false), TurnMode::Hold);
    }

    #[test]
    fn limits_are_validated() {
        assert!(StreamGuard::default().validate().is_ok());
        assert!(StreamGuard::default().chunk_chars(0).validate().is_err());
        assert!(StreamGuard::default().overlap_chars(31).validate().is_err());
        assert!(StreamGuard::default().overlap_chars(32).validate().is_ok());
        assert!(StreamGuard::default().max_windows(0).validate().is_err());
        assert!("nope".parse::<StreamGuardMode>().is_err());
        assert_eq!("chunked".parse::<StreamGuardMode>().unwrap(), StreamGuardMode::Chunked);
    }

    #[test]
    fn visible_length_folds_and_skips_invisible() {
        assert_eq!(visible_length("abc"), 3);
        assert_eq!(visible_length("a\u{200b}b"), 2, "zero width space is invisible");
        assert_eq!(visible_length("a   b"), 3, "a whitespace run counts once");
        assert_eq!(visible_length("\u{fb01}"), 2, "NFKC expands the ligature");
        assert_eq!(visible_length("e\u{301}"), 1, "combining marks add no width");
        assert_eq!(visible_length(""), 0);
    }

    #[test]
    fn windows_hold_back_the_overlap_and_show_the_rest() {
        let mut gate = TextGate::new(true, StreamGuard::new(StreamGuardMode::Chunked).chunk_chars(50).overlap_chars(32));
        let text: String = (0..49).map(|i| char::from(b'a' + (i % 26) as u8)).collect();
        gate.add(&text);
        assert!(gate.next_window().is_none(), "needs chunk_chars new characters");
        gate.add("Z");
        let (s, e) = gate.next_window().unwrap();
        assert_eq!((s, e), (0, 50));
        let raw = gate.raw_slice(s, e);
        let shown = gate.accept(s, e, &raw);
        assert_eq!(shown.chars().count(), 18, "50 - 32 held back");
        assert_eq!(gate.done(), 18);
        // the next window starts at the held-back text
        gate.add(&"y".repeat(50));
        let (s2, e2) = gate.next_window().unwrap();
        assert_eq!((s2, e2), (18, 100));
        assert!(gate.next_window().is_some());
    }

    #[test]
    fn a_rewrite_that_reaches_into_the_held_part_is_not_shown_yet() {
        let mut gate = TextGate::new(true, StreamGuard::new(StreamGuardMode::Chunked).chunk_chars(60).overlap_chars(32));
        let raw: String = format!("{}{}", "x".repeat(40), "SECRET".to_string() + &"y".repeat(14));
        gate.add(&raw);
        let (s, e) = gate.next_window().unwrap();
        // pretend a guardrail scrubbed SECRET (inside the held tail)
        let checked = raw.replace("SECRET", "[R]");
        let shown = gate.accept(s, e, &checked);
        assert_eq!(shown, "x".repeat(28), "only the unchanged raw prefix before the held part is shown");
        assert_eq!(gate.done(), 28);
    }

    #[test]
    fn offsets_count_characters_not_bytes() {
        let mut gate = TextGate::new(true, StreamGuard::new(StreamGuardMode::Chunked).chunk_chars(40).overlap_chars(32));
        let raw: String = "\u{e9}".repeat(40); // 40 chars, 80 bytes
        gate.add(&raw);
        let (s, e) = gate.next_window().unwrap();
        assert_eq!((s, e), (0, 40));
        let shown = gate.accept(s, e, &raw);
        assert_eq!(shown.chars().count(), 8);
    }

    #[test]
    fn show_rest_refuses_to_change_shown_text() {
        let mut gate = TextGate::new(true, StreamGuard::new(StreamGuardMode::Chunked).chunk_chars(40).overlap_chars(32));
        let raw = "a".repeat(40);
        gate.add(&raw);
        let (s, e) = gate.next_window().unwrap();
        gate.accept(s, e, &raw);
        assert_eq!(gate.shown_text(), "a".repeat(8));
        assert_eq!(gate.show_rest(&"a".repeat(40)).as_deref(), Some(&*"a".repeat(32)));
        let mut gate2 = TextGate::new(true, StreamGuard::default().chunk_chars(40).overlap_chars(32));
        gate2.add(&raw);
        let (s, e) = gate2.next_window().unwrap();
        gate2.accept(s, e, &raw);
        assert!(gate2.show_rest("changed").is_none(), "a checked answer that changes shown text conflicts");
    }

    #[test]
    fn max_windows_exhausts_the_gate() {
        let mut gate = TextGate::new(true, StreamGuard::new(StreamGuardMode::Chunked).chunk_chars(40).overlap_chars(32).max_windows(1));
        gate.add(&"a".repeat(200));
        let (s, e) = gate.next_window().unwrap();
        gate.accept(s, e, &gate.raw_slice(s, e));
        assert!(gate.exhausted());
        assert!(gate.next_window().is_none());
    }
}
