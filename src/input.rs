use crate::error::{Error, Result};
/// Native trained speaker choices.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Voice {
    #[default]
    Female,
    Male,
}
impl Voice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Female => "female",
            Self::Male => "male",
        }
    }
}
pub const LANGUAGES: &[&str] = &[
    "American English",
    "British English",
    "English",
    "Arabic",
    "Chinese",
    "Danish",
    "Dutch",
    "Finnish",
    "French",
    "German",
    "Greek",
    "Hebrew",
    "Italian",
    "Japanese",
    "Korean",
    "Polish",
    "Portuguese",
    "Spanish",
    "Swedish",
    "Turkish",
];

/// Request options. Sampling matches the integrated reference service.
#[derive(Clone, Debug)]
pub struct Request {
    pub text: String,
    pub voice: Voice,
    pub language: String,
    pub seed: Option<u64>,
    /// Maximum generated slots per <=400-character segment; default 4096.
    pub max_slots: usize,
}
impl Request {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: Voice::Female,
            language: "American English".into(),
            seed: None,
            max_slots: 4096,
        }
    }
    /// Checks the request without a model; `Synthesizer::synthesize` also calls this.
    pub fn validate(&self) -> Result<()> {
        if self.text.trim().is_empty() {
            return Err(Error::InvalidInput("empty text".into()));
        }
        if self.text.len() > 1_000_000 {
            return Err(Error::InvalidInput("text exceeds 1 MB".into()));
        }
        if self
            .text
            .chars()
            .any(|c| c.is_control() && !c.is_whitespace())
            || self.text.contains("<|")
        {
            return Err(Error::InvalidInput(
                "control characters or reserved token delimiters".into(),
            ));
        }
        if !LANGUAGES.contains(&self.language.as_str()) {
            return Err(Error::InvalidInput("unsupported language".into()));
        }
        if !(1..=4096).contains(&self.max_slots) {
            return Err(Error::InvalidInput("max_slots must be 1..=4096".into()));
        }
        Ok(())
    }
}
/// Split on Unicode boundaries, preferring sentences then words; preserve all non-whitespace.
pub fn segments(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text.trim();
    while rest.chars().count() > 400 {
        let limit = rest
            .char_indices()
            .nth(400)
            .map(|(i, _)| i)
            .unwrap_or(rest.len());
        let head = &rest[..limit];
        let boundary = head
            .char_indices()
            .rev()
            .find(|(i, c)| *i > limit / 2 && ['.', '!', '?', '\n'].contains(c))
            .map(|(i, c)| i + c.len_utf8())
            .or_else(|| {
                head.char_indices()
                    .rev()
                    .find(|(i, c)| *i > 0 && c.is_whitespace())
                    .map(|(i, _)| i)
            })
            .unwrap_or(limit);
        out.push(&rest[..boundary]);
        rest = rest[boundary..].trim_start();
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode_segmentation_is_lossless() {
        for text in [
            "Hello 世界. ".repeat(130),
            "界".repeat(900),
            "a ".repeat(900),
            "x".repeat(900),
        ] {
            let pieces = segments(&text);
            assert!(pieces.iter().all(|p| p.chars().count() <= 400));
            let compact = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
            assert_eq!(compact(&pieces.join("")), compact(&text));
        }
    }
    #[test]
    fn invalid_requests() {
        for text in ["", "  ", "\0", "<|audio|>"] {
            assert!(Request::new(text).validate().is_err());
        }
        let mut r = Request::new("Hello");
        r.max_slots = 0;
        assert!(r.validate().is_err());
        r.max_slots = 4096;
        r.language = "invalid".into();
        assert!(r.validate().is_err());
    }
}
