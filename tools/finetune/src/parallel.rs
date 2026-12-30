//! Synchronous data parallel SGD. Every replica reads the same parameter
//! snapshot. Only the coordinator publishes an update.
use crate::{Item, Result, Weights};
use candle_core::{DType, Device, Tensor, Var};
use serde_json::Value;
use std::collections::BTreeMap;
use std::thread;

#[derive(Default)]
struct Sums {
    loss: f64,
    gradients: BTreeMap<String, Tensor>,
}

impl Sums {
    fn add(&mut self, name: &str, gradient: Tensor) -> Result<()> {
        if let Some(previous) = self.gradients.get_mut(name) {
            *previous = previous.add(&gradient)?;
        } else {
            self.gradients.insert(name.to_owned(), gradient);
        }
        Ok(())
    }
}

fn transfer(tensor: &Tensor, to: &Device) -> candle_core::Result<Tensor> {
    // Some GPU pairs cannot copy directly between their CUDA contexts.
    match tensor.to_device(to) {
        Err(_) if tensor.device().is_cuda() && to.is_cuda() => {
            tensor.to_device(&Device::Cpu)?.to_device(to)
        }
        result => result,
    }
}

fn accumulate<T>(
    weights: &Weights,
    items: &[T],
    loss: &impl Fn(&Weights, &T) -> Result<Tensor>,
) -> Result<Sums> {
    let mut sums = Sums::default();
    // Backpropagate one unpadded example at a time so activations are
    // released before the next forward pass, even on long sequences.
    for item in items {
        let value = loss(weights, item)?;
        let scalar = value.to_scalar::<f32>()?;
        if !scalar.is_finite() {
            return Err("non-finite training loss".into());
        }
        sums.loss += f64::from(scalar);
        let mut gradients = value.backward()?;
        for (name, var) in weights {
            if let Some(gradient) = gradients.remove(var.as_tensor()) {
                sums.add(name, gradient.detach())?;
            }
        }
    }
    Ok(sums)
}

fn parallel<T: Sync>(
    weights: &Weights,
    devices: &[Device],
    items: &[T],
    loss: &(impl Fn(&Weights, &T) -> Result<Tensor> + Sync),
) -> Result<Sums> {
    let primary = &devices[0];
    let base = items.len() / devices.len();
    let extra = items.len() % devices.len();
    thread::scope(|scope| {
        let mut jobs = Vec::with_capacity(devices.len());
        for (i, device) in devices.iter().enumerate() {
            let start = i * base + i.min(extra);
            let chunk = &items[start..start + base + usize::from(i < extra)];
            jobs.push(thread::Builder::new().spawn_scoped(scope, move || {
                if device.same_device(primary) {
                    return accumulate(weights, chunk, loss);
                }
                let mut replica = Weights::new();
                for (name, var) in weights {
                    let copy = transfer(&var.as_detached_tensor(), device)?;
                    replica.insert(name.clone(), Var::from_tensor(&copy)?);
                }
                let sums = accumulate(&replica, chunk, loss)?;
                device.synchronize()?;
                Ok(sums)
            })?);
        }
        // Always join every worker, even when one fails. Reduce in device
        // order, keeping raw sums so an uneven split weights examples equally.
        let parts: Vec<_> = jobs.into_iter().map(|job| job.join()).collect();
        let mut total = Sums::default();
        for part in parts {
            let sums = part.map_err(|_| "training replica panicked")??;
            total.loss += sums.loss;
            for (name, gradient) in sums.gradients {
                total.add(&name, transfer(&gradient, primary)?)?;
            }
        }
        Ok(total)
    })
}

fn update<T: Sync>(
    weights: &mut Weights,
    devices: &[Device],
    items: &[T],
    rate: f64,
    loss: impl Fn(&Weights, &T) -> Result<Tensor> + Sync,
) -> Result<f64> {
    if devices.is_empty() || items.is_empty() || weights.is_empty() {
        return Err("training requires devices, examples and weights".into());
    }
    if !rate.is_finite() || rate <= 0.0 {
        return Err("expected a positive finite learning rate".into());
    }
    let primary = &devices[0];
    if weights
        .values()
        .any(|v| v.dtype() != DType::F32 || !v.device().same_device(primary))
    {
        return Err("expected FP32 weights on the first training device".into());
    }
    let devices = &devices[..devices.len().min(items.len())];
    let mut sums = if devices.len() == 1 {
        accumulate(weights, items, &loss)?
    } else {
        parallel(weights, devices, items, &loss)?
    };
    if sums.gradients.is_empty() {
        return Err("loss is disconnected from all training parameters".into());
    }

    // Divide the gradient sum by N, then clip the global mean to unit
    // length. Combining the divisors saves a pass over all parameters.
    let squares = sums
        .gradients
        .values()
        .map(|g| g.sqr()?.sum_all())
        .collect::<candle_core::Result<Vec<_>>>()?;
    let norm = Tensor::stack(&squares, 0)?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f64::from)
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() {
        return Err("non-finite global gradient norm".into());
    }
    let count = items.len() as f64;
    let scale = -rate / count.max(norm);
    let mut next = Weights::new();
    let mut checks = Vec::with_capacity(weights.len());
    for (name, var) in weights.iter() {
        let updated = match sums.gradients.remove(name) {
            Some(g) => {
                let value = var.as_detached_tensor().add(&g.affine(scale, 0.)?)?;
                Var::from_tensor(&value)?
            }
            None => var.clone(),
        };
        checks.push(updated.as_detached_tensor().sum_all()?);
        next.insert(name.clone(), updated);
    }
    // One readback for the entire candidate. Never mutate shared Vars in
    // place, since a later tensor operation or device sync could fail.
    if Tensor::stack(&checks, 0)?
        .to_vec1::<f32>()?
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err("non-finite updated training parameters".into());
    }
    primary.synchronize()?;
    *weights = next;
    Ok(sums.loss / count)
}

pub(crate) fn step(
    weights: &mut Weights,
    devices: &[Device],
    items: &[Item],
    encoder: &Value,
    config: &Value,
    rate: f64,
) -> Result<f64> {
    update(weights, devices, items, rate, |w, item| {
        crate::loss(w, item, encoder, config)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(x: f32) -> Result<Var> {
        Ok(Var::new(&[x], &Device::Cpu)?)
    }

    fn squared_error(w: &Weights, target: &f64) -> Result<Tensor> {
        Ok(w["x"].affine(1., -*target)?.sqr()?.sum_all()?)
    }

    #[test]
    fn uneven_replicas_agree_with_single_cpu() -> Result<()> {
        let examples = [0., 0., 0.75];
        for replicas in [1, 2, 4] {
            let mut w = Weights::from([("x".into(), scalar(0.)?)]);
            let devices = vec![Device::Cpu; replicas];
            let loss = update(&mut w, &devices, &examples, 0.5, squared_error)?;
            assert_eq!(loss, 0.1875);
            assert_eq!(w["x"].to_vec1::<f32>()?, [0.25]);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires two CUDA devices"]
    fn uneven_cuda_replicas_reduce_onto_the_primary() -> Result<()> {
        let devices = [Device::new_cuda(0)?, Device::new_cuda(1)?];
        let mut w = Weights::from([("x".into(), Var::new(&[0f32], &devices[0])?)]);
        let loss = update(&mut w, &devices, &[0., 0., 0.75], 0.5, squared_error)?;
        assert_eq!(loss, 0.1875);
        assert!(w["x"].device().same_device(&devices[0]));
        assert_eq!(w["x"].to_vec1::<f32>()?, [0.25]);
        Ok(())
    }

    #[test]
    fn clipping_applies_to_the_whole_model() -> Result<()> {
        let mut w = Weights::from([("x".into(), scalar(0.)?), ("y".into(), scalar(0.)?)]);
        update(&mut w, &[Device::Cpu], &[()], 1., |w, _| {
            Ok(w["x"]
                .affine(3., 0.)?
                .add(&w["y"].affine(4., 0.)?)?
                .sum_all()?)
        })?;
        assert!((w["x"].to_vec1::<f32>()?[0] + 0.6).abs() < 1e-6);
        assert!((w["y"].to_vec1::<f32>()?[0] + 0.8).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn failed_replica_or_invalid_derivative_never_publishes() -> Result<()> {
        let mut w = Weights::from([("x".into(), scalar(0.)?)]);
        let devices = [Device::Cpu, Device::Cpu];
        assert!(update(&mut w, &devices, &[1., f64::NAN], 1., squared_error).is_err());
        assert!(
            update(&mut w, &devices, &[()], 1., |w, _| {
                Ok(w["x"].sqrt()?.sum_all()?)
            })
            .is_err()
        );
        assert_eq!(w["x"].to_vec1::<f32>()?, [0.]);
        Ok(())
    }

    #[test]
    fn overflow_in_last_parameter_keeps_the_whole_snapshot() -> Result<()> {
        let mut w = Weights::from([("x".into(), scalar(0.)?), ("y".into(), scalar(f32::MAX)?)]);
        let result = update(
            &mut w,
            &[Device::Cpu],
            &[()],
            f64::from(f32::MAX),
            |w, _| Ok(w["x"].add(&w["y"])?.affine(-0.5, 0.)?.sum_all()?),
        );
        assert!(result.is_err());
        assert_eq!(w["x"].to_vec1::<f32>()?, [0.]);
        assert_eq!(w["y"].to_vec1::<f32>()?, [f32::MAX]);
        Ok(())
    }
}
