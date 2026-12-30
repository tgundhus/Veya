//! Check token ranges without constructing a tree of every vocabulary and merge entry.
use crate::Result;
use serde::de::{IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

#[derive(Deserialize)]
struct Tokenizer {
    model: Model,
    #[serde(default, deserialize_with = "added_tokens")]
    added_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct Model {
    #[serde(deserialize_with = "vocab")]
    vocab: usize,
}

fn vocab<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<usize, D::Error> {
    struct Vocabulary;
    impl<'de> Visitor<'de> for Vocabulary {
        type Value = usize;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a nonempty token-to-ID mapping or Unigram vocabulary")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<usize, M::Error> {
            let mut last = None;
            while let Some((_, id)) = map.next_entry::<IgnoredAny, usize>()? {
                last = last.max(Some(id));
            }
            last.ok_or_else(|| serde::de::Error::custom("empty vocabulary"))
        }

        fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> std::result::Result<usize, S::Error> {
            let mut count = 0usize;
            while seq.next_element::<(IgnoredAny, f64)>()?.is_some() {
                count += 1;
            }
            count
                .checked_sub(1)
                .ok_or_else(|| serde::de::Error::custom("empty vocabulary"))
        }
    }
    d.deserialize_any(Vocabulary)
}

fn added_tokens<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Option<usize>, D::Error> {
    #[derive(Deserialize)]
    struct Token {
        id: usize,
    }
    struct Added;
    impl<'de> Visitor<'de> for Added {
        type Value = Option<usize>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("added token definitions")
        }
        fn visit_seq<S: SeqAccess<'de>>(
            self,
            mut seq: S,
        ) -> std::result::Result<Self::Value, S::Error> {
            let mut last = None;
            while let Some(token) = seq.next_element::<Token>()? {
                last = last.max(Some(token.id));
            }
            Ok(last)
        }
    }
    d.deserialize_seq(Added)
}

pub fn copy(input: &Path, output: &Path, rows: usize) -> Result<()> {
    const LIMIT: u64 = 128 << 20;
    let mut source = File::open(input)?.take(LIMIT + 1);
    if io::copy(&mut source, &mut File::create_new(output)?)? > LIMIT {
        return Err("tokenizer exceeds 128 MiB".into());
    }
    // Read back the exact bytes published with the model. Never reopen the
    // original path between validation and the copy.
    let tokenizer: Tokenizer = serde_json::from_reader(BufReader::new(File::open(output)?))?;
    if tokenizer.model.vocab >= rows || tokenizer.added_tokens.is_some_and(|id| id >= rows) {
        return Err("tokenizer ID outside embedding table".into());
    }
    Ok(())
}
