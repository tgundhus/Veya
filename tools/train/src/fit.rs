//! Frozen-feature fine-tuning. The shared scalar bias cancels exactly inside
//! softmax, so its gradient is zero. Only the last weight vector is learned.
use crate::Result;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Serialize;

pub(crate) struct Sample {
    pub features: Vec<f32>,
    pub target: Vec<f32>,
    pub qtype: i64,
}

impl Sample {
    pub fn logits(&self, weights: &[f32], bias: f32) -> Vec<f64> {
        self.features
            .chunks_exact(weights.len())
            .map(|row| {
                row.iter()
                    .zip(weights)
                    .fold(bias as f64, |acc, (&x, &w)| acc + x as f64 * w as f64)
            })
            .collect()
    }
}

#[derive(Serialize)]
pub(crate) struct Metrics {
    rows: usize,
    pub cross_entropy: f64,
    top_one: usize,
}

// Subtract the maximum before exponentiating, also for the CE itself.
// Taking the log after softmax would turn a confidently wrong prediction
// into infinity on underflow.
fn softmax(logits: &[f64]) -> (Vec<f64>, f64) {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<_> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum = p.iter().sum::<f64>();
    p.iter_mut().for_each(|x| *x /= sum);
    (p, max + sum.ln())
}

fn winner(scores: &[f64]) -> usize {
    (1..scores.len()).fold(0, |i, j| if scores[j] > scores[i] { j } else { i })
}

pub(crate) fn evaluate(data: &[Sample], w: &[f32]) -> Result<Metrics> {
    let mut ce = 0.;
    let mut correct = 0;
    for row in data {
        let logits = row.logits(w, 0.);
        let (_, normalizer) = softmax(&logits);
        ce += logits
            .iter()
            .zip(&row.target)
            .map(|(&x, &y)| (normalizer - x) * y as f64)
            .sum::<f64>();
        if row.target[winner(&logits)] == row.target.iter().copied().fold(0., f32::max) {
            correct += 1;
        }
    }
    if data.is_empty() || !ce.is_finite() {
        return Err("expected finite predictions on a nonempty dataset".into());
    }
    Ok(Metrics {
        rows: data.len(),
        cross_entropy: ce / data.len() as f64,
        top_one: correct,
    })
}

fn proper_reward(prob: &[f64], row: &Sample) -> f64 {
    let (mut log, mut dot, mut norm, mut cdf, mut rps) = (0., 0., 0., 0., 0.);
    for (&p, &y) in prob.iter().zip(&row.target) {
        log += y as f64 * p.ln().max(-9.21);
        dot += p * y as f64;
        norm += p * p;
        cdf += p - y as f64;
        rps += cdf * cdf;
    }
    let ordinal = if row.qtype == 1 {
        rps / (prob.len() - 1) as f64
    } else {
        0.
    };
    log + 0.75 * dot / norm.sqrt() - ordinal
}

// Gaussian policy gradient with four centered perturbations per example.
// Normalize advantages within a row. This keeps rows of different widths
// independent of their order in the training file.
fn rlcd(row: &Sample, logits: &[f64], rng: &mut StdRng, grad: &mut [f64]) {
    const SIGMA: f64 = 0.25;
    let mut draws = Vec::with_capacity(4);
    for _ in 0..4 {
        let mut noise: Vec<_> = logits
            .iter()
            .map(|_| {
                let radius = (-2. * (1. - rng.random::<f64>()).ln()).sqrt();
                SIGMA * radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
            })
            .collect();
        let mean = noise.iter().sum::<f64>() / noise.len() as f64;
        for x in &mut noise {
            *x -= mean;
        }
        let noisy: Vec<_> = logits.iter().zip(&noise).map(|(l, n)| l + n).collect();
        draws.push((proper_reward(&softmax(&noisy).0, row), noise));
    }
    let mean = draws.iter().map(|x| x.0).sum::<f64>() / 4.;
    let std = (draws.iter().map(|x| (x.0 - mean).powi(2)).sum::<f64>() / 3.).sqrt();
    for (reward, noise) in draws {
        let advantage = (reward - mean) / (std + 1e-6);
        for (d, n) in grad.iter_mut().zip(noise) {
            *d -= advantage * n / (4. * SIGMA * SIGMA);
        }
    }
}

fn gradient(data: &[Sample], weights: &[f32], mut rng: Option<&mut StdRng>) -> Vec<f64> {
    let mut gradient = vec![0.; weights.len()];
    for row in data {
        let logits = row.logits(weights, 0.);
        let mut deltas = softmax(&logits).0;
        for (d, &y) in deltas.iter_mut().zip(&row.target) {
            *d -= y as f64;
        }
        if let Some(rng) = rng.as_deref_mut() {
            rlcd(row, &logits, rng, &mut deltas);
        }
        for (delta, inputs) in deltas.iter().zip(row.features.chunks_exact(weights.len())) {
            for (g, &x) in gradient.iter_mut().zip(inputs) {
                *g += delta * x as f64;
            }
        }
    }
    for g in &mut gradient {
        *g /= data.len() as f64;
    }
    gradient
}

pub(crate) fn train(
    data: &[Sample],
    weights: &mut Vec<f32>,
    lr: f64,
    epochs: usize,
    previous: u64,
    noisy: bool,
) -> Result<Vec<f64>> {
    let mut history = vec![evaluate(data, weights)?.cross_entropy];
    for epoch in 0..epochs {
        let seed = previous
            .checked_add(epoch as u64)
            .ok_or("invalid resume epoch")?;
        let mut rng = StdRng::seed_from_u64(seed);
        let grad = gradient(data, weights, noisy.then_some(&mut rng));
        let norm = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() {
            return Err("non-finite gradient".into());
        }
        let mut step = lr / norm.max(1.);
        let mut improved = false;
        for _ in 0..16 {
            let candidate: Vec<f32> = weights
                .iter()
                .zip(&grad)
                .map(|(&w, &g)| (w as f64 - step * g) as f32)
                .collect();
            let next = evaluate(data, &candidate)?.cross_entropy;
            if next < *history.last().unwrap() {
                *weights = candidate;
                history.push(next);
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }
    Ok(history)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Sample {
        Sample {
            features: vec![1., 2., 1., -2., -1., -3.],
            target: vec![0.7, 0.2, 0.1],
            qtype: 1,
        }
    }

    #[test]
    fn matches_finite_differences_for_a_soft_target() {
        let rows = [fixture()];
        let w = [0.25, -0.125];
        let grad = gradient(&rows, &w, None);
        for (i, &g) in grad.iter().enumerate() {
            let mut pair = [w, w];
            pair[0][i] -= 0.001;
            pair[1][i] += 0.001;
            let [before, after] = pair.map(|x| evaluate(&rows, &x).unwrap().cross_entropy);
            assert!(((after - before) / 0.002 - g).abs() < 1e-4);
        }
    }

    #[test]
    fn learns_and_resumes_without_resetting_noise() {
        for noisy in [false, true] {
            let mut one = vec![0.; 2];
            let mut split = one.clone();
            let rows = [fixture()];
            let losses = train(&rows, &mut one, 0.01, 6, 0, noisy).unwrap();
            assert!(losses.len() >= 2 && losses.windows(2).all(|x| x[1] < x[0]));
            train(&rows, &mut split, 0.01, 3, 0, noisy).unwrap();
            train(&rows, &mut split, 0.01, 3, 3, noisy).unwrap();
            assert_eq!(one, split);
        }
    }

    #[test]
    fn loss_stays_finite_for_extreme_logits() {
        let m = evaluate(&[fixture()], &[1000., -1000.]).unwrap();
        assert!(m.cross_entropy.is_finite() && m.cross_entropy > 500.);
    }
}
