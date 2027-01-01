//! Frozen-feature fine-tuning. The shared scalar bias cancels exactly inside
//! softmax, so its gradient is zero. Only the last weight vector is learned.
use crate::Result;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Plan {
    pub loss: String,
    pub learning_rate: f64,
    pub threads: usize,
    pub seed: u64,
    pub label_smoothing: f64,
    pub patience: Option<usize>,
}

impl Plan {
    pub fn validate(&self, validation: bool) -> Result<()> {
        if !matches!(self.loss.as_str(), "soft-ce" | "rlcd")
            || !(1..=64).contains(&self.threads)
            || !(self.learning_rate > 0. && self.learning_rate <= 1.)
            || !(0.0..1.0).contains(&self.label_smoothing)
        {
            return Err("invalid optimizer settings, see --help".into());
        }
        if let Some(patience) = self.patience
            && (!validation || !(1..=1000).contains(&patience))
        {
            return Err("--patience needs 1 to 1000 steps and --validation".into());
        }
        Ok(())
    }
}

pub(crate) struct History {
    pub training: Vec<f64>,
    pub validation: Vec<f64>,
    pub selected: usize,
    pub stop_reason: &'static str,
}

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

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<_> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum = p.iter().sum::<f64>();
    p.iter_mut().for_each(|x| *x /= sum);
    p
}

fn winner(scores: &[f64]) -> usize {
    (1..scores.len()).fold(0, |i, j| if scores[j] > scores[i] { j } else { i })
}

pub(crate) fn evaluate(data: &[Sample], w: &[f32]) -> Result<Metrics> {
    let mut ce = 0.;
    let mut correct = 0;
    for row in data {
        let logits = row.logits(w, 0.);
        let best = winner(&logits);
        let max = logits[best];
        // Keep the normalizer in shifted coordinates. Adding a large common
        // offset before subtracting each logit can round the entire loss away.
        // The winning term contributes exactly one to the sum.
        let log_sum = logits[..best]
            .iter()
            .chain(&logits[best + 1..])
            .map(|x| (x - max).exp())
            .sum::<f64>()
            .ln_1p();
        ce += logits
            .iter()
            .zip(&row.target)
            .map(|(&x, &y)| ((max - x) + log_sum) * y as f64)
            .sum::<f64>();
        if row.target[best] == row.target.iter().copied().fold(0., f32::max) {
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
// Normalize advantages within each row, so a high reward on a different
// question does not skew this question's gradient.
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
        draws.push((proper_reward(&softmax(&noisy), row), noise));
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
        let mut deltas = softmax(&logits);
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
    validation: Option<&[Sample]>,
    weights: &mut Vec<f32>,
    plan: &Plan,
    epochs: usize,
    previous: u64,
) -> Result<History> {
    plan.validate(validation.is_some())?;
    let mut history = History {
        training: vec![evaluate(data, weights)?.cross_entropy],
        validation: Vec::new(),
        selected: 0,
        stop_reason: "epochs",
    };
    let mut best = Vec::new();
    let monitor = plan.patience.zip(validation);
    if let Some((_, held)) = monitor {
        history
            .validation
            .push(evaluate(held, weights)?.cross_entropy);
        best.clone_from(weights);
    }
    for epoch in 0..epochs {
        let index = previous
            .checked_add(epoch as u64)
            .ok_or("invalid resume epoch")?;
        let mut rng = StdRng::seed_from_u64(plan.seed.wrapping_add(index));
        let grad = gradient(data, weights, (plan.loss == "rlcd").then_some(&mut rng));
        let norm = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() {
            return Err("non-finite gradient".into());
        }
        let mut step = plan.learning_rate / norm.max(1.);
        let mut improved = false;
        for _ in 0..16 {
            let candidate: Vec<f32> = weights
                .iter()
                .zip(&grad)
                .map(|(&w, &g)| (w as f64 - step * g) as f32)
                .collect();
            let next = evaluate(data, &candidate)?.cross_entropy;
            if next < *history.training.last().unwrap() {
                *weights = candidate;
                history.training.push(next);
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            history.stop_reason = "training_plateau";
            break;
        }
        if let Some((patience, held)) = monitor {
            let score = evaluate(held, weights)?.cross_entropy;
            history.validation.push(score);
            if score < history.validation[history.selected] {
                history.selected = epoch + 1;
                best.clone_from(weights);
            } else if epoch + 1 - history.selected >= patience {
                history.stop_reason = "patience";
                break;
            }
        } else {
            history.selected = epoch + 1;
        }
    }
    if monitor.is_some() {
        // Discard validation regressions even when the run hit its step limit.
        // The resume counter must describe precisely these restored weights.
        *weights = best;
    }
    Ok(history)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> Plan {
        Plan {
            loss: "soft-ce".into(),
            learning_rate: 0.01,
            threads: 1,
            seed: 0,
            label_smoothing: 0.0,
            patience: None,
        }
    }

    fn fixture() -> Sample {
        Sample {
            features: vec![1., 2., 1., -2., -1., -3.],
            target: vec![0.7, 0.2, 0.1],
            qtype: 1,
        }
    }

    #[test]
    #[ignore = "requires local tokenizer under VEYA_TEST_MODEL"]
    fn sparse_named_and_dense_wire_labels_train_identically() -> Result<()> {
        use serde_json::{Value, json};
        use std::io::Write;

        let case: Value =
            serde_json::from_str(include_str!("../../../veya-rust/tests/fixtures/noul.json"))?;
        let mut sparse = case["named"].clone();
        sparse["gold"] = json!({"urgent":{"probabilities":{"true":1}}});
        let mut dense = sparse.clone();
        dense["gold"]["urgent"]["probabilities"]["false"] = json!(0);
        dense["questions"]["urgent"] = case["wire"][0].clone();
        let mut rows = tempfile::NamedTempFile::new()?;
        writeln!(rows, "{sparse}")?;
        writeln!(rows, "{dense}")?;

        let path = std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL");
        let examples = veya_train::load(std::path::Path::new(&path), rows.path(), 0.1)?;
        let [a, b] = examples.as_slice() else {
            panic!("expected two supervised questions")
        };
        assert_eq!(a.ids, b.ids);
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.target, [0., 1.]);
        assert_eq!(b.target, a.target);
        let grad = |item: &veya_train::Item| {
            let sample = Sample {
                features: vec![1., 2., -1., 0.5],
                target: item.target.clone(),
                qtype: item.qtype,
            };
            gradient(&[sample], &[0.25, -0.125], None)
        };
        assert_eq!(grad(a), grad(b));
        Ok(())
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
            let mut config = plan();
            if noisy {
                config.loss = "rlcd".into();
            }
            let mut one = vec![0.; 2];
            let mut split = one.clone();
            let rows = [fixture()];
            let losses = train(&rows, None, &mut one, &config, 6, 0)
                .unwrap()
                .training;
            assert!(losses.len() >= 2 && losses.windows(2).all(|x| x[1] < x[0]));
            train(&rows, None, &mut split, &config, 3, 0).unwrap();
            train(&rows, None, &mut split, &config, 3, 3).unwrap();
            assert_eq!(one, split);
        }
    }

    #[test]
    fn validation_restores_best_projection_on_patience_or_step_limit() {
        let binary = |p: f32| Sample {
            features: vec![1., -1.],
            target: vec![p, 1. - p],
            qtype: 2,
        };
        let rows = [binary(1.)];
        // The first update puts p near 0.73. Further updates fit the hard
        // training label more closely but generalize worse on the held-out row.
        for epochs in [2, 10] {
            let mut weights = vec![0.];
            let config = Plan {
                patience: Some(2),
                learning_rate: 0.5,
                ..plan()
            };
            let result = train(
                &rows,
                Some(&[binary(0.73)]),
                &mut weights,
                &config,
                epochs,
                0,
            )
            .unwrap();
            assert_eq!(result.selected, 1);
            assert_eq!(weights, [0.5]);
            assert_eq!(
                result.stop_reason,
                if epochs == 2 { "epochs" } else { "patience" }
            );
            assert_eq!(result.validation.len(), epochs.min(3) + 1);
        }
    }

    #[test]
    fn retains_input_if_every_update_hurts_validation() {
        let mut weights = vec![0.; 2];
        let held = Sample {
            target: vec![0.0, 0.0, 1.0],
            ..fixture()
        };
        let config = Plan {
            patience: Some(1),
            ..plan()
        };
        let result = train(&[fixture()], Some(&[held]), &mut weights, &config, 4, 0).unwrap();
        assert_eq!(result.selected, 0);
        assert_eq!(weights, [0., 0.]);
        assert_eq!(result.stop_reason, "patience");
    }

    #[test]
    fn loss_preserves_ties_and_margins_under_large_common_offsets() {
        let rows = [Sample {
            features: vec![1., 0., 1., 1.],
            target: vec![0.25, 0.75],
            qtype: 2,
        }];
        let loss = |offset, margin| evaluate(&rows, &[offset, margin]).unwrap().cross_entropy;
        for sign in [-1., 1.] {
            let tied = loss(sign * f32::MAX, 0.);
            assert!((tied - std::f64::consts::LN_2).abs() < 1e-12);
            // A one-unit margin is still exactly representable at this offset.
            let shifted = loss(sign * 2f32.powi(51), 1.);
            assert!((shifted - (0.25 + (-1f64).exp().ln_1p())).abs() < 1e-12);
        }
    }

    #[test]
    fn loss_stays_finite_for_extreme_logits() {
        let m = evaluate(&[fixture()], &[1000., -1000.]).unwrap();
        assert!(m.cross_entropy.is_finite() && m.cross_entropy > 500.);
        let rows = [Sample {
            features: vec![f32::MAX, -f32::MAX],
            target: vec![1., 0.],
            qtype: 2,
        }];
        let nearly_certain = evaluate(&rows, &[20. / f32::MAX]).unwrap().cross_entropy;
        assert!(nearly_certain > 0. && nearly_certain < f64::EPSILON);
        assert_eq!(evaluate(&rows, &[f32::MAX]).unwrap().cross_entropy, 0.);
        let wrong = evaluate(&rows, &[-f32::MAX]).unwrap().cross_entropy;
        assert_eq!(wrong, 2. * f64::from(f32::MAX).powi(2));
    }
}
