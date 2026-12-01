//! QBZ's own recommendation engine.
//!
//! One pipeline, four stages, each a pure step over traits so it runs the
//! same in the Qt app, in `qbzd` and in tests:
//!
//! 1. [`retrieve`]: every [`Retriever`] proposes scored candidates; the
//!    results are merged by identity.
//! 2. [`rank`]: a [`Ranker`] turns the per-signal scores into one score.
//! 3. [`rerank`]: MMR keeps the list relevant but spread across artists.
//! 4. [`Resolver`]: each candidate becomes a playable item, or is dropped.
//!
//! The crate knows nothing about Qobuz, the local library or the UI. Hosts
//! implement the traits.

pub mod candidate;
pub mod engine;
pub mod graph;
pub mod graph_retriever;
pub mod graph_store;
pub mod learn;
pub mod rank;
pub mod rerank;
pub mod retrieve;
pub mod sequence;

pub use candidate::{Candidate, CandidateKey, Seed, Signal};
pub use engine::{Engine, Exclusions, Recommendation, Request};
pub use graph::{ArtistGraph, Edge, EdgeSource, GraphParams};
pub use graph_retriever::{ArtistTracks, GraphRetriever};
pub use graph_store::{default_ttls, GraphStore, Neighbour, SourceTtls};
pub use learn::{BlendedRanker, Context, Daypart, LogisticModel, Sample};
pub use rank::{LinearRanker, Ranker};
pub use rerank::{diversify, DiversityParams};
pub use retrieve::{Resolver, RetrieveError, Retriever, Scored};
pub use sequence::{smooth_order, SequenceFeatures, SequenceItem};
