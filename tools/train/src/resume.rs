//! Resume only when the projection, data seen by the optimizer and its settings
//! still agree. This protects against accidentally mixing two local runs. The
//! fingerprint is not an authenticity check for an untrusted checkpoint.
use crate::{
    Result,
    fit::{Plan, Sample},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct State {
    version: u32,
    plan: Plan,
    fingerprint: String,
}

pub(crate) fn read(model: &Path, required: bool) -> Result<(u64, Option<State>)> {
    let path = model.join("fit.json");
    if !required && !path.try_exists()? {
        return Ok((0, None));
    }
    let metadata = path
        .symlink_metadata()
        .map_err(|_| "--resume requires a trainer output containing fit.json")?;
    if !metadata.is_file() || metadata.len() > 1024 * 1024 {
        return Err("invalid resume metadata".into());
    }
    let mut report: Value = serde_json::from_reader(fs::File::open(path)?)?;
    let completed = report["epochs_completed"]
        .as_u64()
        .ok_or("missing completed epoch count")?;
    if !required {
        return Ok((completed, None));
    }
    let state: State = serde_json::from_value(report["resume"].take()).map_err(
        |_| "missing or invalid resume metadata, use --model alone for transfer learning",
    )?;
    if state.version != 1 {
        return Err("unsupported resume format".into());
    }
    Ok((completed, Some(state)))
}

impl State {
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    pub fn verify(&self, actual: &Self) -> Result<()> {
        if self.fingerprint != actual.fingerprint {
            return Err("resume mismatch in training inputs, validation data, checkpoint or optimizer state".into());
        }
        Ok(())
    }
}

// Hash the actual feature vectors rather than file names. This catches
// changes in the frozen model, tokenizer and label order without retaining
// private requests or their individual hashes.
pub(crate) struct Inputs(Sha256);

impl Inputs {
    pub fn new(train: &[Sample], validation: Option<&[Sample]>) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"veya-train/fixed-scorer/v1");
        let mut buffer = Vec::new();
        for data in [train, validation.unwrap_or_default()] {
            hash.update((data.len() as u64).to_le_bytes());
            for row in data {
                hash.update(row.qtype.to_le_bytes());
                for values in [&row.features, &row.target] {
                    hash.update((values.len() as u64).to_le_bytes());
                    buffer.clear();
                    buffer.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                    hash.update(&buffer);
                }
            }
        }
        Self(hash)
    }

    pub fn checkpoint(&self, plan: &Plan, epoch: u64, weights: &[f32], bias: f32) -> Result<State> {
        let mut hash = self.0.clone();
        hash.update(serde_json::to_vec(plan)?);
        hash.update(epoch.to_le_bytes());
        hash.update(bias.to_le_bytes());
        for value in weights {
            hash.update(value.to_le_bytes());
        }
        Ok(State {
            version: 1,
            plan: plan.clone(),
            fingerprint: format!("{:x}", hash.finalize()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::train;
    use serde_json::json;

    fn fixture(n: f32) -> Sample {
        Sample {
            features: vec![n, 2., -1., -2.],
            target: vec![1., 0.],
            qtype: 2,
        }
    }

    #[test]
    fn strict_restart_replays_optimizer_and_rejects_mixed_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let plan = Plan {
            loss: "rlcd".into(),
            seed: 718,
            learning_rate: 0.003,
            threads: 2,
            label_smoothing: 0.0,
            patience: None,
        };
        let samples = [fixture(2.), fixture(3.)];
        let inputs = Inputs::new(&samples, None);
        let mut weights = vec![0., 0.];
        train(&samples, None, &mut weights, &plan, 2, 0).unwrap();
        let state = inputs.checkpoint(&plan, 2, &weights, 0.).unwrap();
        let report = json!({"epochs_completed":2,"resume":state});
        fs::write(
            dir.path().join("fit.json"),
            serde_json::to_vec(&report).unwrap(),
        )
        .unwrap();
        let (epoch, loaded) = read(dir.path(), true).unwrap();
        let loaded = loaded.unwrap();
        let restored = loaded.plan();
        loaded
            .verify(&inputs.checkpoint(restored, epoch, &weights, 0.).unwrap())
            .unwrap();
        let reversed = Inputs::new(&[fixture(3.), fixture(2.)], None);
        for wrong in [
            reversed.checkpoint(restored, 2, &weights, 0.),
            inputs.checkpoint(restored, 3, &weights, 0.),
            inputs.checkpoint(restored, 2, &[1., 0.], 0.),
            Inputs::new(&samples, Some(&samples)).checkpoint(restored, 2, &weights, 0.),
            inputs.checkpoint(
                &Plan {
                    seed: 0,
                    ..restored.clone()
                },
                2,
                &weights,
                0.,
            ),
        ] {
            assert!(loaded.verify(&wrong.unwrap()).is_err());
        }
        train(&samples, None, &mut weights, restored, 2, epoch).unwrap();
        let mut continuous = vec![0., 0.];
        train(&samples, None, &mut continuous, &plan, 4, 0).unwrap();
        assert_eq!(weights, continuous);
    }

    #[test]
    fn older_reports_remain_usable_as_starting_points() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("fit.json"), r#"{"epochs_completed":8}"#).unwrap();
        assert_eq!(read(dir.path(), false).unwrap().0, 8);
        assert!(read(dir.path(), true).is_err());
    }
}
