//! User settings for engine-built mixes, and their mapping to engine
//! parameters. Defaults reproduce the behaviour before the settings existed.

use std::collections::BTreeMap;

use qbz_reco_engine::{DiversityParams, Signal};
use serde::{Deserialize, Serialize};

pub const MAX_FAMILIAR_PERCENT: u8 = 60;
pub const MIN_TRACKS_PER_ARTIST: u8 = 1;
pub const MAX_TRACKS_PER_ARTIST: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Variety {
    Low,
    Medium,
    High,
}

impl Variety {
    /// MMR lambda: higher keeps relevance order, lower spreads artists more.
    fn lambda(self) -> f32 {
        match self {
            Variety::Low => 0.9,
            Variety::Medium => 0.7,
            Variety::High => 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RepeatWindow {
    Off,
    Day,
    Week,
    Month,
}

impl RepeatWindow {
    /// Tracks played within this many seconds are left out. 0 = none.
    pub fn seconds(self) -> i64 {
        const DAY: i64 = 24 * 60 * 60;
        match self {
            RepeatWindow::Off => 0,
            RepeatWindow::Day => DAY,
            RepeatWindow::Week => 7 * DAY,
            RepeatWindow::Month => 30 * DAY,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RecoPrefs {
    /// Most a mix may contain from the user's own listening sessions,
    /// 0..=[`MAX_FAMILIAR_PERCENT`].
    pub familiar_percent: u8,
    pub tracks_per_artist: u8,
    pub variety: Variety,
    pub repeat_window: RepeatWindow,
    pub use_qobuz_suggestions: bool,
    pub use_listening_sessions: bool,
    /// Background analysis of local and cached tracks (on device only).
    pub analyse_audio: bool,
    /// Order engine mixes for tempo, loudness and key flow.
    pub smooth_transitions: bool,
    /// Record what mixes showed and learn the ranking from plays and skips.
    /// Off: fixed weights only, and nothing is recorded.
    pub learn_from_listening: bool,
}

impl Default for RecoPrefs {
    fn default() -> Self {
        Self {
            familiar_percent: 30,
            tracks_per_artist: 2,
            variety: Variety::Medium,
            repeat_window: RepeatWindow::Day,
            use_qobuz_suggestions: true,
            use_listening_sessions: true,
            analyse_audio: true,
            smooth_transitions: true,
            learn_from_listening: true,
        }
    }
}

impl RecoPrefs {
    /// Values in range, and at least one source on. When both sources are
    /// off (an old or hand-edited file), both are turned back on.
    pub fn normalized(mut self) -> Self {
        self.familiar_percent = self.familiar_percent.min(MAX_FAMILIAR_PERCENT);
        self.tracks_per_artist = self
            .tracks_per_artist
            .clamp(MIN_TRACKS_PER_ARTIST, MAX_TRACKS_PER_ARTIST);
        if !self.use_qobuz_suggestions && !self.use_listening_sessions {
            self.use_qobuz_suggestions = true;
            self.use_listening_sessions = true;
        }
        self
    }

    pub fn diversity(&self) -> DiversityParams {
        DiversityParams {
            lambda: self.variety.lambda(),
            max_per_artist: usize::from(self.tracks_per_artist),
        }
    }

    /// The familiar cap applies only while Qobuz suggestions can fill the
    /// rest. With sessions as the only source, a cap would empty the mix.
    pub fn max_share(&self) -> BTreeMap<Signal, f32> {
        if !self.use_qobuz_suggestions {
            return BTreeMap::new();
        }
        BTreeMap::from([(Signal::CoPlay, f32::from(self.familiar_percent) / 100.0)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_behaviour_before_settings() {
        let prefs = RecoPrefs::default();
        assert_eq!(prefs.max_share()[&Signal::CoPlay], 0.3);
        assert_eq!(prefs.diversity(), DiversityParams::default());
        assert_eq!(prefs.repeat_window.seconds(), 24 * 60 * 60);
    }

    #[test]
    fn normalized_clamps_and_keeps_one_source_on() {
        let prefs = RecoPrefs {
            familiar_percent: 99,
            tracks_per_artist: 0,
            use_qobuz_suggestions: false,
            use_listening_sessions: false,
            ..RecoPrefs::default()
        }
        .normalized();
        assert_eq!(prefs.familiar_percent, MAX_FAMILIAR_PERCENT);
        assert_eq!(prefs.tracks_per_artist, MIN_TRACKS_PER_ARTIST);
        assert!(prefs.use_qobuz_suggestions && prefs.use_listening_sessions);
    }

    #[test]
    fn sessions_only_has_no_familiar_cap() {
        let prefs = RecoPrefs {
            use_qobuz_suggestions: false,
            ..RecoPrefs::default()
        };
        assert!(prefs.max_share().is_empty());
    }

    #[test]
    fn json_round_trip_and_missing_fields_use_defaults() {
        let prefs = RecoPrefs {
            variety: Variety::High,
            repeat_window: RepeatWindow::Week,
            ..RecoPrefs::default()
        };
        let json = serde_json::to_string(&prefs).unwrap();
        assert!(json.contains("\"repeatWindow\":\"week\""), "{json}");
        assert_eq!(serde_json::from_str::<RecoPrefs>(&json).unwrap(), prefs);
        let partial: RecoPrefs = serde_json::from_str(r#"{"familiarPercent":10}"#).unwrap();
        assert_eq!(partial.familiar_percent, 10);
        assert_eq!(partial.tracks_per_artist, 2);
        assert!(partial.analyse_audio, "rows stored before the setting existed default to on");
    }
}
