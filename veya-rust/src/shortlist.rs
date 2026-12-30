//! Narrow large choice catalogs before model inference. Scores from a reduced
//! question apply only to the retained labels. Use a separate action policy.

use std::collections::HashSet;
use std::sync::OnceLock;

pub use laya::{
    CacheInfo, CachedEmbed, DEFAULT_CACHE_MAXSIZE, DEFAULT_SHORTLIST_K, DEFAULT_TOURNAMENT_GROUP,
    LayaShortlist, ShortlistInfo, TournamentInfo,
};
use laya::{LayaError, LayaPredictor};
use serde::Serialize;
use serde_json::Value;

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

fn check_catalog(options: &[(&str, &str)]) -> Result<(), Error> {
    let mut labels = HashSet::with_capacity(options.len());
    if options.is_empty()
        || options
            .iter()
            .any(|&(label, _)| label.trim().is_empty() || !labels.insert(label))
    {
        return Err(Error::InvalidChoice("provide unique nonblank labels"));
    }
    Ok(())
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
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
    check_catalog(options)?;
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
    let query: HashSet<_> = words(state).chain(words(instructions)).collect();
    let mut scores: Vec<_> = options
        .iter()
        .map(|&(label, description)| {
            let terms: HashSet<_> = words(label).chain(words(description)).collect();
            let norm = (terms.len() as f64 * query.len() as f64).sqrt();
            let similarity = if norm == 0.0 {
                0.0
            } else {
                terms.intersection(&query).count() as f64 / norm
            };
            (label, similarity)
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (labels, scores) = scores
        .into_iter()
        .take(k)
        .map(|(label, score)| (label.to_owned(), score))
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
    check_catalog(options)?;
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
        run: impl FnOnce(&dyn LayaPredictor) -> laya::Result<Prediction>,
    ) -> Result<Prediction, Error> {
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
        self.checked_rounds(|predictor| {
            LayaShortlist::predict(predictor, state, questions, embed, k)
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
        self.checked_rounds(|predictor| {
            LayaShortlist::predict_tournament(predictor, state, questions, group_size)
        })
    }
}
