//! Shared checkpoint and supervision inputs for both offline Rust trainers.
#![forbid(unsafe_code)]

mod dataset;

pub use dataset::{Item, compatible_csv, load};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn regular(dir: &Path, name: &str) -> Result<PathBuf> {
    let path = dir.join(name);
    let metadata = path.symlink_metadata()?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(format!("expected regular file {name}").into());
    }
    Ok(path)
}

pub const TOKENIZER_CONFIG: &str = "tokenizer/tokenizer_config.json";

// Use the same special-token definitions during encoding and after publication.
pub fn tokenizer_config(dir: &Path) -> Result<Option<PathBuf>> {
    for name in [TOKENIZER_CONFIG, "tokenizer_config.json"] {
        if dir.join(name).try_exists()? {
            let path = regular(dir, name)?;
            if path.metadata()?.len() > 1 << 20 {
                return Err("tokenizer configuration exceeds 1 MiB".into());
            }
            return Ok(Some(path));
        }
    }
    Ok(None)
}
