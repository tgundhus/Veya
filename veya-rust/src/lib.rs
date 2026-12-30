//! Local typed predictions, structured decisions and selection from a caller-supplied catalog.
#![forbid(unsafe_code)]

pub mod hooks;
mod prediction;
pub mod routing;
mod selection;
pub mod shortlist;

use std::num::NonZeroU32;
use std::path::Path;

pub use laya::{
    Answer, BatchOptions, LayaPresets as Presets, LayaResult as Prediction, LongOptions,
    MinConfidence, PredictOptions, Question, QuestionSet,
};
use laya::{LayaEngine, LayaOptions};
use ort::environment::{Environment, EnvironmentBuilder, GlobalThreadPoolOptions};
pub use selection::{ChoicePolicy, Decision, Outcome, PreparedChoice};
use serde_json::Value;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("expected a local checkpoint directory")]
    ModelDirectory,
    #[error("could not load ONNX Runtime: {0}")]
    Runtime(String),
    #[error("invalid choice policy or catalog: {0}")]
    InvalidChoice(&'static str),
    #[error("invalid state, question, schema or prediction options")]
    InvalidInput,
    #[error("state or question options exceeded the model budget")]
    Truncated,
    #[error("incomplete or invalid prediction")]
    InvalidOutput,
    #[error("local inference failed: {0}")]
    Inference(#[source] Box<dyn std::error::Error + Send + Sync>),
}

impl From<laya::LayaError> for Error {
    fn from(error: laya::LayaError) -> Self {
        use laya::LayaError::*;
        match error {
            NoMarkers { .. } => Self::Truncated,
            InvalidQuestion(_)
            | InvalidState(_)
            | InvalidMinConfidence(_)
            | InvalidWindow(_)
            | UnsupportedAggregate(_)
            | SchemaError(_) => Self::InvalidInput,
            _ => Self::Inference(Box::new(error)),
        }
    }
}

/// Optional conservative budget for each question, including the state and options.
/// Actual truncation and collapsed options are always rejected.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum InputLimit {
    #[default]
    None,
    /// Require fewer tokens than the configured question head budget.
    Head,
    /// Require fewer tokens than the configured total model budget.
    Model,
}

impl InputLimit {
    fn reached(self, tokens: u32, config: &laya::LayaConfig) -> bool {
        let budget = match self {
            Self::None => return false,
            Self::Head => config.head_max_len,
            Self::Model => config.max_len,
        };
        tokens as usize >= budget
    }
}

fn load_runtime(runtime: &Path) -> Result<EnvironmentBuilder, Error> {
    // Initialize the dynamic loader before creating any ORT objects. The implicit
    // loader would panic if the library were missing.
    if !runtime.is_absolute() || !runtime.is_file() {
        return Err(Error::Runtime(
            "supply an absolute path to the runtime library".into(),
        ));
    }
    ort::init_from(runtime).map_err(|err| Error::Runtime(err.to_string()))
}

fn local_options(directory: &Path) -> Result<LayaOptions, Error> {
    if !directory.is_dir() {
        return Err(Error::ModelDirectory);
    }
    Ok(LayaOptions {
        model_directory: Some(directory.to_owned()),
        allow_download: false,
        ..Default::default()
    })
}

/// Shared CPU pool for a process that owns its ONNX Runtime environment.
/// Construct once before loading any engines. Workers sleep between operations.
pub struct Runtime(Environment);

impl Runtime {
    pub fn new(runtime: &Path, threads: NonZeroU32) -> Result<Self, Error> {
        let builder = load_runtime(runtime)?;
        let pool = GlobalThreadPoolOptions::default()
            .with_intra_threads(threads.get() as usize)
            .and_then(|pool| pool.with_inter_threads(1))
            .and_then(|pool| pool.with_spin_control(false))
            .map_err(|err| Error::Runtime(err.to_string()))?;
        builder
            .with_telemetry(false)
            .with_global_thread_pool(pool)
            .build()
            .map(Self)
            .map_err(|err| Error::Runtime(err.to_string()))
    }

    pub fn open(&self, directory: &Path) -> Result<Engine, Error> {
        let mut options = local_options(directory)?;
        // Setting either thread count here would force a separate session pool.
        options.environment = Some(self.0.clone());
        Ok(Engine(LayaEngine::create(options)?))
    }
}

/// Reuse one local ONNX session across requests. The caller supplies a trusted model.
pub struct Engine(LayaEngine);

impl Engine {
    /// A missing directory is an error, never a request to search a cache or download a model.
    pub fn open(
        directory: impl AsRef<Path>,
        runtime: impl AsRef<Path>,
        threads: NonZeroU32,
    ) -> Result<Self, Error> {
        let mut options = local_options(directory.as_ref())?;
        let _builder = load_runtime(runtime.as_ref())?;
        options.intra_op_threads = Some(threads.get());
        options.inter_op_threads = Some(1);
        Ok(Self(LayaEngine::create(options)?))
    }

    /// Each group runs separately. Combining questions can change the quantization
    /// range of a dynamic INT8 graph and thereby change the winning label.
    pub fn select(
        &self,
        state: impl Into<Value>,
        catalog: &PreparedChoice,
    ) -> Result<Decision, Error> {
        self.select_limited(state, catalog, InputLimit::None)
    }

    /// Apply the same budget to every group, including order verification.
    pub fn select_limited(
        &self,
        state: impl Into<Value>,
        catalog: &PreparedChoice,
        limit: InputLimit,
    ) -> Result<Decision, Error> {
        let state = state.into();
        catalog.evaluate(|questions| {
            catalog.decode(
                questions,
                self.0.predict(state.clone(), questions),
                self.0.config(),
                limit,
            )
        })
    }
}
