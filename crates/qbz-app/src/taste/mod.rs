//! Taste profile: what the user likes, derived from their own history.
//!
//! Pure code over plain inputs. The host reads the listen log, favorites and
//! playlist history and passes them in, so the profile is the same in the Qt
//! app, in `qbzd` and in tests.

pub mod coplay;
pub mod dailyq;
pub mod home;
pub mod impressions;
pub mod infinite;
pub mod keys;
pub mod own_history;
pub mod pick;
pub mod prefs;
pub mod profile;
pub mod service;

pub use coplay::{CoPlayIndex, CoPlayRetriever};
pub use keys::{ArtistKey, TrackKey};
pub use pick::weighted_pick;
pub use profile::{ArtistTaste, SignalKind, TasteParams, TasteProfile, TasteSignal};
pub use service::{NoSignals, SignalSource, TasteService};
