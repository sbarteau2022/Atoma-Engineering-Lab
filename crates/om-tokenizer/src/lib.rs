//! Tokenizer and chat template at the server edge.
//!
//! Outside the model boundary: the one place text enters the system. A model
//! never sees a string; it sees the ids this crate produces (ONE_MIND.md §3.2,
//! §3.4.2, hole `H-TOKENIZER-01`).
//!
//! Created by packet P2-23.

use om_ir::OmError;
use std::fs;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer as Inner;

/// A loaded tokenizer and, when present, its chat template.
#[derive(Debug)]
pub struct Tokenizer {
    inner: Inner,
    dir: PathBuf,
    chat_template: Option<String>,
}

impl Tokenizer {
    pub fn from_dir(dir: &Path) -> Result<Self, OmError> {
        Self::load(dir)
    }
    pub fn from_directory(dir: &Path) -> Result<Self, OmError> {
        Self::load(dir)
    }
    pub fn from_checkpoint(dir: &Path) -> Result<Self, OmError> {
        Self::load(dir)
    }
    pub fn from_checkpoint_dir(dir: &Path) -> Result<Self, OmError> {
        Self::load(dir)
    }
    pub fn load(dir: &Path) -> Result<Self, OmError> {
        let tokenizer_path = dir.join("tokenizer.json");
        let bytes = fs::read(&tokenizer_path).map_err(|e| {
            OmError::Refused(format!(
                "tokenizer: cannot read {} ({})",
                tokenizer_path.display(),
                e
            ))
        })?;
        // Validate that it is at least a JSON object. `Tokenizer::from_file` does
        // its own check, but reporting the file name and the cause is the whole
        // point of the server edge.
        let _: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
            OmError::Refused(format!(
                "tokenizer: {} is not valid JSON ({})",
                tokenizer_path.display(),
                e
            ))
        })?;
        // Write it to a temporary? from_file takes a path; the bytes are already
        // on disk, so load by path.
        let inner = Inner::from_file(&tokenizer_path).map_err(|e| {
            OmError::Refused(format!(
                "tokenizer: {} cannot be loaded ({})",
                tokenizer_path.display(),
                e
            ))
        })?;

        // Chat template: prefer a standalone file, fall back to tokenizer_config.json.
        let chat_template = load_chat_template(dir)?;

        Ok(Self {
            inner,
            dir: dir.to_path_buf(),
            chat_template,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self, OmError> {
        // Accept either a tokenizer.json path or its directory.
        if path.is_dir() {
            return Self::load(path);
        }
        if path.file_name().and_then(|n| n.to_str()) == Some("tokenizer.json") {
            if let Some(parent) = path.parent() {
                return Self::load(parent);
            }
        }
        Err(OmError::Refused(format!(
            "tokenizer: expected a checkpoint directory or a tokenizer.json file, got {}",
            path.display()
        )))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, OmError> {
        self.encode_with_special_tokens(text, true)
    }
    pub fn encode_with_special_tokens(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, OmError> {
        let encoding = self.inner.encode(text, add_special_tokens).map_err(|e| {
            OmError::Refused(format!("tokenizer: encode failed ({e})"))
        })?;
        Ok(encoding.get_ids().to_vec())
    }
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, OmError> {
        self.encode(text)
    }
    pub fn tokens(&self, text: &str) -> Result<Vec<u32>, OmError> {
        self.encode(text)
    }
    pub fn token_count(&self, text: &str) -> Result<usize, OmError> {
        Ok(self.encode(text)?.len())
    }
    pub fn count_tokens(&self, text: &str) -> Result<usize, OmError> {
        self.token_count(text)
    }
    pub fn count(&self, text: &str) -> Result<usize, OmError> {
        self.token_count(text)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, OmError> {
        self.inner.decode(ids, true).map_err(|e| {
            OmError::Refused(format!("tokenizer: decode failed ({e})"))
        })
    }
}

/// Free-function aliases, for callers that prefer them.
pub fn load(dir: &Path) -> Result<Tokenizer, OmError> {
    Tokenizer::load(dir)
}
pub fn load_tokenizer(dir: &Path) -> Result<Tokenizer, OmError> {
    Tokenizer::load(dir)
}
pub fn tokenizer_from_dir(dir: &Path) -> Result<Tokenizer, OmError> {
    Tokenizer::load(dir)
}
pub fn from_dir(dir: &Path) -> Result<Tokenizer, OmError> {
    Tokenizer::load(dir)
}
pub fn open(dir: &Path) -> Result<Tokenizer, OmError> {
    Tokenizer::load(dir)
}

fn load_chat_template(dir: &Path) -> Result<Option<String>, OmError> {
    let standalone = dir.join("chat_template.jinja");
    if standalone.is_file() {
        let bytes = fs::read(&standalone).map_err(|e| {
            OmError::Refused(format!(
                "tokenizer: cannot read {} ({})",
                standalone.display(),
                e
            ))
        })?;
        let text = String::from_utf8(bytes).map_err(|e| {
            OmError::Refused(format!(
                "tokenizer: {} is not UTF-8 ({})",
                standalone.display(),
                e
            ))
        })?;
        return Ok(Some(text));
    }
    let config = dir.join("tokenizer_config.json");
    if config.is_file() {
        let bytes = fs::read(&config).map_err(|e| {
            OmError::Refused(format!("tokenizer: cannot read {} ({})", config.display(), e))
        })?;
        let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
            OmError::Refused(format!(
                "tokenizer: {} is not valid JSON ({})",
                config.display(),
                e
            ))
        })?;
        if let Some(t) = value.get("chat_template").and_then(|v| v.as_str()) {
            return Ok(Some(t.to_string()));
        }
    }
    Ok(None)
}
