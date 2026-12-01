//! Background audio analysis: content features of the user's tracks,
//! stored per user, for audio-based recommendations.
//!
//! - [`store`]: `<user>/audio_features.db`.
//! - [`worker`]: the paced loop the host starts after login.
//!
//! Features never leave the device.

pub mod sequencing;
pub mod store;
pub mod worker;

pub use sequencing::smooth_tracks;
pub use store::{item_key, AudioFeatureStore};
pub use worker::{run_worker, AnalysisJob, JobSource, WorkerGate, WorkerParams};
