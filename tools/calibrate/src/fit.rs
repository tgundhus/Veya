use serde_json::{Value, json};
use std::collections::BTreeMap;

#[cfg(test)]
mod tests;

const TYPES: [&str; 3] = ["choice", "score", "noul"];
const MIN_TYPE: usize = 10;
const MIN_BUCKET: usize = 2000;
const MIN_T: f64 = 0.5;
const MAX_T: f64 = 5.0;

pub struct Row {
    kind: usize,
    bucket: String,
    // Centering at the maximum keeps every exp argument non-positive.
    logits: Vec<f64>,
    target_mean: f64,
    correct: bool,
}

fn argmax(values: &[f64]) -> usize {
    (1..values.len()).fold(0, |best, i| if values[i] > values[best] { i } else { best })
}

fn vector(v: &Value) -> Option<Vec<f64>> {
    let a = v.as_array()?;
    if a.is_empty() || a.len() > 8192 {
        return None;
    }
    a.iter()
        .map(|x| x.as_f64().filter(|n| n.abs() <= f64::from(f32::MAX)))
        .collect()
}

impl Row {
    pub fn parse(value: &Value) -> Option<Self> {
        let (kind, z, t, k) = match value {
            Value::Object(m)
                if m.keys()
                    .all(|k| matches!(k.as_str(), "qtype" | "logits" | "target" | "k")) =>
            {
                (
                    m.get("qtype")?,
                    m.get("logits")?,
                    m.get("target")?,
                    m.get("k"),
                )
            }
            Value::Array(a) if matches!(a.len(), 3 | 4) => (&a[0], &a[1], &a[2], a.get(3)),
            _ => return None,
        };
        let kind = match kind.as_str() {
            Some(name) => TYPES.iter().position(|v| *v == name)?,
            None => usize::try_from(kind.as_u64()?)
                .ok()
                .filter(|&i| i < TYPES.len())?,
        };
        let mut logits = vector(z)?;
        let target = vector(t)?;
        let width = match k {
            Some(n) => usize::try_from(n.as_u64()?).ok()?,
            None => logits.len(),
        };
        if logits.len() != target.len()
            || !(1..=logits.len()).contains(&width)
            || (TYPES[kind] == "noul" && width != 2)
        {
            return None;
        }
        logits.truncate(width);
        let target = &target[..width];
        let total = target.iter().sum::<f64>();
        if target.iter().any(|&n| n < 0.0) || (total - 1.0).abs() > 1.1e-5 {
            return None;
        }
        let best = argmax(&logits);
        let max = logits[best];
        for z in &mut logits {
            *z -= max;
        }
        let band = match width {
            1..=2 => "2",
            3..=5 => "3-5",
            6..=10 => "6-10",
            _ => "11+",
        };
        Some(Self {
            kind,
            bucket: format!("{}:{band}", TYPES[kind]),
            target_mean: target.iter().zip(&logits).map(|(p, z)| p * z).sum::<f64>() / total,
            correct: best == argmax(target),
            logits,
        })
    }

    fn moments(&self, beta: f64) -> (f64, f64) {
        self.logits.iter().fold((0.0, 0.0), |(sum, first), &z| {
            let weight = (z * beta).exp();
            (sum + weight, first + weight * z)
        })
    }
}

// Cross entropy is convex in inverse temperature. Its derivative is the
// predicted mean logit minus the target mean, even for ragged soft labels.
fn fit(rows: &[&Row]) -> f64 {
    let gradient = |beta| {
        rows.iter()
            .map(|row| {
                let (sum, first) = row.moments(beta);
                first / sum - row.target_mean
            })
            .sum::<f64>()
    };
    if gradient(1.0) == 0.0 {
        return 1.0;
    }
    let (mut lo, mut hi) = (1.0 / MAX_T, 1.0 / MIN_T);
    if gradient(lo) >= 0.0 {
        return MAX_T;
    }
    if gradient(hi) <= 0.0 {
        return MIN_T;
    }
    for _ in 0..40 {
        let mid = (lo + hi) * 0.5;
        if gradient(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    2.0 / (lo + hi)
}

#[derive(Clone)]
pub struct Temperatures {
    by_type: [f64; 3],
    by_bucket: BTreeMap<String, f64>,
}

// Match the exporter and trainer, including numeric strings in older checkpoints.
// Preserve unfitted settings and apply the runtime bounds only when scoring.
fn temperature(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.trim().parse().ok())
        .filter(|t| t.is_finite() && *t > 0.0)
}

impl Temperatures {
    pub fn from_config(config: &Value) -> Option<Self> {
        let map = config.as_object()?;
        let mut by_type = [1.0; 3];
        if let Some(types) = map.get("temperature") {
            let [choice, score, noul] = types.as_array()?.as_slice() else {
                return None;
            };
            by_type = [
                temperature(choice)?,
                temperature(score)?,
                temperature(noul)?,
            ];
        }
        let mut by_bucket = BTreeMap::new();
        if let Some(buckets) = map.get("temperature_by_options") {
            for (key, value) in buckets.as_object()? {
                by_bucket.insert(key.clone(), temperature(value)?);
            }
        }
        Some(Self { by_type, by_bucket })
    }

    pub fn apply(&self, config: &mut Value) {
        config["temperature"] = json!(self.by_type);
        config["temperature_by_options"] = json!(self.by_bucket);
    }

    pub fn refit(&mut self, rows: &[Row]) -> Value {
        let mut counts = BTreeMap::new();
        let mut informative = BTreeMap::new();
        let mut fitted = Vec::new();
        for (i, name) in TYPES.iter().enumerate() {
            let mut subset = Vec::new();
            let mut groups: BTreeMap<&str, (usize, Vec<&Row>)> = BTreeMap::new();
            for row in rows.iter().filter(|r| r.kind == i) {
                let (count, group) = groups.entry(&row.bucket).or_default();
                *count += 1;
                // Equal logits stay uniform at every temperature. After centering,
                // these rows (including singletons) contain only zeros.
                if row.logits.iter().any(|&z| z != 0.0) {
                    subset.push(row);
                    group.push(row);
                }
            }
            // A stale bucket would silently shadow a freshly fitted type.
            if subset.len() >= MIN_TYPE {
                fitted.push(*name);
                self.by_type[i] = fit(&subset);
                let prefix = format!("{name}:");
                self.by_bucket.retain(|key, _| !key.starts_with(&prefix));
            }
            for (key, (count, group)) in groups {
                counts.insert(key, count);
                informative.insert(key, group.len());
                if group.len() >= MIN_BUCKET {
                    self.by_bucket.insert(key.to_owned(), fit(&group));
                }
            }
        }
        json!({
            "n":rows.len(), "n_by_bucket":counts, "fitted_types":fitted,
            "n_informative":informative.values().sum::<usize>(),
            "n_informative_by_bucket":informative
        })
    }

    pub fn evaluate(&self, rows: &[Row]) -> Value {
        let mut residual = [0_f64; 15];
        let mut loss = 0.0;
        let mut accuracy = 0.0;
        for row in rows {
            let t = self
                .by_bucket
                .get(&row.bucket)
                .unwrap_or(&self.by_type[row.kind])
                .clamp(MIN_T, MAX_T);
            let (sum, _) = row.moments(1.0 / t);
            let confidence = 1.0 / sum;
            let correct = if row.correct { 1.0 } else { 0.0 };
            let bin = (confidence * 15.0).ceil() as usize - 1;
            residual[bin] += confidence - correct;
            accuracy += correct;
            loss += sum.ln() - row.target_mean / t;
        }
        let n = rows.len() as f64;
        let ece = residual.iter().map(|x| x.abs()).sum::<f64>() / n;
        json!({"n":rows.len(), "accuracy":accuracy/n, "ece":ece, "nll":loss/n})
    }
}
