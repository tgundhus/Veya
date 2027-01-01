//! Narrow large choice catalogs before model inference. Scores from a reduced
//! question apply only to the retained labels. Use a separate action policy.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::OnceLock;

pub use laya::{
    CacheInfo, CachedEmbed, DEFAULT_CACHE_MAXSIZE, DEFAULT_SHORTLIST_K, DEFAULT_TOURNAMENT_GROUP,
    LayaShortlist, ShortlistInfo, TournamentInfo,
};
use laya::{LayaError, LayaPredictor};
use serde::Serialize;
use serde_json::Value;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use crate::selection::check_catalog;
use crate::{Engine, Error, Prediction, QuestionSet};

#[derive(Debug, PartialEq, Serialize)]
pub struct Shortlist {
    pub labels: Vec<String>,
    pub scores: Option<Vec<f64>>,
    pub n: usize,
    pub k: usize,
    pub passthrough: bool,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Tournament {
    pub labels: Vec<String>,
    pub n: usize,
    pub rounds: usize,
}

fn words(text: &str) -> impl Iterator<Item = Cow<'_, str>> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(|word| {
            if word.is_ascii() && !word.bytes().any(|b| b.is_ascii_uppercase()) {
                Cow::Borrowed(word)
            } else {
                Cow::Owned(word.to_lowercase())
            }
        })
}

fn add_words<'a>(out: &mut impl Extend<Cow<'a, str>>, text: &'a str) {
    // Compose before splitting so a combining mark cannot divide a name.
    // Keep caller labels unchanged and borrow words on the common path.
    if text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes {
        out.extend(words(text));
    } else {
        let normalized = text.nfc().collect::<String>();
        out.extend(words(&normalized).map(|word| Cow::Owned(word.into_owned())));
    }
}

/// Rank by the cosine of binary word vectors. This deterministic local fallback
/// needs no embeddings. Ties preserve caller order, including zero-overlap labels.
/// For caller-supplied vectors use [`LayaShortlist::shortlist_choice`].
pub fn shortlist_choice(
    state: &str,
    instructions: &str,
    options: &[(&str, &str)],
    k: usize,
) -> Result<Shortlist, Error> {
    if k == 0 {
        return Err(Error::InvalidChoice("k must be positive"));
    }
    check_catalog(options, None)?;
    let n = options.len();
    if k >= n {
        return Ok(Shortlist {
            labels: options.iter().map(|&(label, _)| label.to_owned()).collect(),
            scores: None,
            n,
            k,
            passthrough: true,
        });
    }
    let mut query = HashSet::new();
    add_words(&mut query, state);
    add_words(&mut query, instructions);
    if query.is_empty() {
        return Ok(Shortlist {
            labels: options[..k]
                .iter()
                .map(|&(label, _)| label.to_owned())
                .collect(),
            scores: Some(vec![0.0; k]),
            n,
            k,
            passthrough: false,
        });
    }
    // Reuse storage for each small option, keeping repeated terms binary.
    let mut terms = Vec::new();
    let mut scores: Vec<_> = options
        .iter()
        .enumerate()
        .map(|(index, &(label, description))| {
            terms.clear();
            add_words(&mut terms, label);
            add_words(&mut terms, description);
            // For short requests, a miss needs no sort or denominator.
            // Count matching query terms only once even in a repeated label.
            let sparse = if query.len() <= 2 {
                let hits = query.iter().filter(|word| terms.contains(word)).count();
                if hits == 0 {
                    return (index, 0.0);
                }
                Some(hits)
            } else {
                None
            };
            terms.sort_unstable();
            terms.dedup();
            // Rank squared cosines before rounding the square root. The
            // query length is common to every option and empty sets score 0.
            let overlap = sparse
                .unwrap_or_else(|| terms.iter().filter(|word| query.contains(*word)).count())
                as f64;
            (index, overlap * overlap / terms.len().max(1) as f64)
        })
        .collect();
    // Include the caller's index so even a tie spanning the cutoff is stable.
    let rank = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    scores.select_nth_unstable_by(k, rank);
    scores[..k].sort_unstable_by(rank);
    let query_len = query.len() as f64;
    let (labels, scores) = scores
        .into_iter()
        .take(k)
        .map(|(index, score)| (options[index].0.to_owned(), (score / query_len).sqrt()))
        .unzip();
    Ok(Shortlist {
        labels,
        scores: Some(scores),
        n,
        k,
        passthrough: false,
    })
}

/// Reduce one catalog for a worker client. Supply a single callback that
/// scores all groups in a round and returns their winners in group order.
/// Call the model once more on the returned finalists for the final answer.
pub fn tournament<'a>(
    options: &[(&'a str, &'a str)],
    group_size: usize,
    mut round: impl FnMut(&[Vec<(&'a str, &'a str)>]) -> Result<Vec<String>, Error>,
) -> Result<Tournament, Error> {
    if group_size < 2 {
        return Err(Error::InvalidChoice("group size must be at least two"));
    }
    check_catalog(options, None)?;
    let mut remaining = options.to_vec();
    let mut rounds = 0;
    while remaining.len() > group_size {
        let n = remaining.len();
        let count = n.div_ceil(group_size);
        // Spread the remainder over this round, using floor(i*n/count) for
        // each boundary without multiplying two possibly large indices.
        let mut carry = 0;
        let mut start = 0;
        let groups: Vec<_> = (0..count)
            .map(|_| {
                carry += n % count;
                let end = start + n / count + carry / count;
                carry %= count;
                let group = remaining[start..end].to_vec();
                start = end;
                group
            })
            .collect();
        let winners = round(&groups)?;
        if winners.len() != count {
            return Err(Error::InvalidOutput);
        }
        remaining.clear();
        for (group, winner) in groups.into_iter().zip(winners) {
            let candidate = group
                .into_iter()
                .find(|&(label, _)| label == winner)
                .ok_or(Error::InvalidOutput)?;
            remaining.push(candidate);
        }
        rounds += 1;
    }
    Ok(Tournament {
        labels: remaining
            .into_iter()
            .map(|(label, _)| label.to_owned())
            .collect(),
        n: options.len(),
        rounds,
    })
}

// Laya's grouping API accepts a predictor that speaks LayaError. Keep the
// original Veya error for callers, including truncation on intermediate rounds.
struct Checked<'a> {
    engine: &'a Engine,
    error: OnceLock<Error>,
}

impl LayaPredictor for Checked<'_> {
    fn predict(&self, state: Value, questions: &QuestionSet) -> laya::Result<Prediction> {
        self.engine.predict(state, questions).map_err(|error| {
            let _ = self.error.set(error);
            LayaError::InvalidQuestion("invalid prediction round".into())
        })
    }
}

impl Engine {
    fn checked_rounds(
        &self,
        questions: &QuestionSet,
        run: impl FnOnce(&dyn LayaPredictor) -> laya::Result<Prediction>,
    ) -> Result<Prediction, Error> {
        // A reduction can discard a colliding option before the engine ever
        // sees both. Check each original catalog using Laya's exact rendering.
        for (_, question) in questions.iter() {
            let Some(choice) = question.as_choice() else {
                continue;
            };
            if choice.labels().any(|label| label.trim().is_empty()) {
                return Err(Error::InvalidChoice("labels must be nonblank"));
            }
            if choice.labels().any(|label| label.contains(": ")) {
                let mut seen = HashSet::with_capacity(choice.options().len());
                for text in laya::SequenceBuilder::render_options(question) {
                    if !seen.insert(text) {
                        return Err(Error::InvalidChoice("option texts must be distinct"));
                    }
                }
            }
        }
        let predictor = Checked {
            engine: self,
            error: OnceLock::new(),
        };
        run(&predictor).map_err(|err| predictor.error.into_inner().unwrap_or_else(|| err.into()))
    }

    /// Run the model on the top `k` labels of each large choice question.
    /// Supply a local embedder returning one same-width row per string. The
    /// query is first, followed by the option texts. Cosines are signed.
    /// Non-choice questions and small catalogs pass through without embedding.
    pub fn predict_shortlist(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        embed: impl Fn(&[String]) -> laya::Result<Vec<Vec<f64>>>,
        k: usize,
    ) -> Result<Prediction, Error> {
        if k == 0 {
            return Err(Error::InvalidInput);
        }
        self.checked_rounds(questions, |predictor| {
            let scaled = |texts: &[String]| {
                let mut rows = embed(texts)?;
                for row in &mut rows {
                    // Leave ordinary inputs untouched. Outside this range,
                    // rescale before Laya squares and sums the components.
                    // Non-finite entries are zeroed by Laya as usual.
                    let peak = row
                        .iter()
                        .filter(|v| v.is_finite())
                        .map(|v| v.abs())
                        .fold(0.0, f64::max);
                    if peak > 0.0 && !(1e-140..=1e140).contains(&peak) {
                        for value in row {
                            *value /= peak;
                        }
                    }
                }
                Ok(rows)
            };
            LayaShortlist::predict(predictor, state, questions, scaled, k)
        })
    }

    /// Score large choice questions in balanced groups until their finalists
    /// fit a single round. The final call also scores non-choice questions.
    pub fn predict_tournament(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        group_size: usize,
    ) -> Result<Prediction, Error> {
        if group_size < 2 {
            return Err(Error::InvalidInput);
        }
        self.checked_rounds(questions, |predictor| {
            LayaShortlist::predict_tournament(predictor, state, questions, group_size)
        })
    }
}
