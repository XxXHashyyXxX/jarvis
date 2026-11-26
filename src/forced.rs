//! Canned replies: if a request matches a key here, Jarvis answers with the
//! value directly, without calling the model.
//!
//! Matching is on the whole request after normalising both sides: lowercase,
//! punctuation and apostrophes removed, whitespace collapsed. So
//! "Thank you." == "thank you" and "What's up?" == "whats up". Write keys the
//! natural way; they're normalised the same way.

use std::collections::HashMap;
use std::sync::LazyLock;

/// Edit this table. Left: what you say. Right: what Jarvis says back.
/// `{sir}` becomes "sir"/"ma'am" for the speaker, or is dropped (with its
/// comma) when a guest's gender is unclear.
const FORCED_RESPONSES: &[(&str, &str)] = &[
    ("thank you", "Always a pleasure, {sir}."),
    ("thanks", "Always a pleasure, {sir}."),
    ("are you there", "At your service, {sir}."),
    ("you there", "At your service, {sir}."),
    ("never mind", "Very well, {sir}."),
    ("good night", "Good night, {sir}."),
    ("good morning", "Good morning, {sir}."),
    (
        "who are you",
        "Just A Rather Very Intelligent System, {sir}.",
    ),
    ("jerk it off a little", "Yes, {sir}, always a pleasure"),
    ("jerk me off a little", "Yes, {sir}, always a pleasure"),
];

static FORCED: LazyLock<HashMap<String, &'static str>> = LazyLock::new(|| {
    FORCED_RESPONSES
        .iter()
        .map(|&(k, v)| (normalize(k), v))
        .collect()
});

/// The canned reply for this request, if there is one.
pub fn lookup(request: &str) -> Option<&'static str> {
    FORCED.get(&normalize(request)).copied()
}

fn normalize(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(c, '\'' | '’'))
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_whisper_style_text() {
        assert_eq!(lookup("Thank you."), Some("Always a pleasure, {sir}."));
        assert_eq!(lookup("  Never mind!  "), Some("Very well, {sir}."));
        assert_eq!(lookup("Thank you for fixing that"), None);
    }

    #[test]
    fn apostrophes_and_case() {
        assert_eq!(normalize("What's UP?"), "whats up");
        assert_eq!(normalize("it’s fine"), "its fine");
    }
}
