//! Smooth ordering of a Qobuz track list with the stored audio features.

use qbz_audio_features::AudioFeatures;
use qbz_models::Track;
use qbz_reco_engine::{smooth_order, SequenceFeatures, SequenceItem};
use qbz_text_utils::artist_key::normalize_artist_key;

use super::store::{item_key, AudioFeatureStore};

pub fn sequence_features(features: &AudioFeatures) -> SequenceFeatures {
    SequenceFeatures {
        bpm: features.bpm,
        loudness_lufs: features.loudness_lufs,
        brightness_hz: Some(features.spectral_centroid_hz).filter(|hz| *hz > 0.0),
        key: features.key.map(|key| (key.tonic, key.minor)),
    }
}

/// Features of a Qobuz track: by ISRC first (shared with local copies),
/// then by the playback cache key.
fn track_features(store: &AudioFeatureStore, track: &Track) -> Option<AudioFeatures> {
    let by_isrc = track
        .isrc
        .as_deref()
        .filter(|isrc| !isrc.trim().is_empty())
        .map(|isrc| item_key(Some(isrc), "qobuz", &track.id.to_string()));
    let by_id = item_key(None, "qobuz", &track.id.to_string());
    by_isrc
        .into_iter()
        .chain(std::iter::once(by_id))
        .find_map(|key| store.get(&key).ok().flatten())
}

/// The same tracks, reordered for smoother transitions. Tracks without
/// features keep their position. Returns the input order on a store error.
pub fn smooth_tracks(tracks: Vec<Track>, store: &AudioFeatureStore) -> Vec<Track> {
    let items: Vec<SequenceItem> = tracks
        .iter()
        .map(|track| SequenceItem {
            artist_key: track
                .performer
                .as_ref()
                .map(|artist| normalize_artist_key(&artist.name))
                .unwrap_or_default(),
            features: track_features(store, track).as_ref().map(sequence_features),
        })
        .collect();
    let analysed = items.iter().filter(|item| item.features.is_some()).count();
    let order = smooth_order(&items);
    log::info!("[audio-analysis] mix order: {analysed} of {} tracks analysed", tracks.len());
    let mut slots: Vec<Option<Track>> = tracks.into_iter().map(Some).collect();
    order
        .into_iter()
        .filter_map(|index| slots.get_mut(index).and_then(Option::take))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use qbz_audio_features::{Key, FEATURES_VERSION};
    use qbz_models::Artist;

    fn track(id: u64, artist: &str, isrc: Option<&str>) -> Track {
        Track {
            id,
            title: format!("T{id}"),
            isrc: isrc.map(String::from),
            performer: Some(Artist {
                name: artist.into(),
                ..Artist::default()
            }),
            ..Track::default()
        }
    }

    fn features(bpm: f32, lufs: f32) -> AudioFeatures {
        AudioFeatures {
            version: FEATURES_VERSION,
            analysed_secs: 90.0,
            bpm: Some(bpm),
            tempo_confidence: 0.9,
            loudness_lufs: Some(lufs),
            loudness_range_lu: Some(4.0),
            rms_dbfs: lufs,
            spectral_centroid_hz: 2_000.0,
            spectral_rolloff_hz: 5_000.0,
            zero_crossing_rate: 0.05,
            chroma: [1.0 / 12.0; 12],
            key: Some(Key {
                tonic: 0,
                minor: false,
                confidence: 0.3,
            }),
        }
    }

    #[test]
    fn features_are_found_by_isrc_or_cache_id() {
        let store = AudioFeatureStore::open_in_memory().unwrap();
        store.put("isrc:ISRC1", &features(120.0, -10.0), 0).unwrap();
        store.put("qobuz:2", &features(170.0, -4.0), 0).unwrap();
        assert!(track_features(&store, &track(1, "a", Some("isrc1"))).is_some());
        assert!(track_features(&store, &track(2, "b", Some("OTHER"))).is_some());
        assert!(track_features(&store, &track(3, "c", None)).is_none());
    }

    #[test]
    fn analysed_tracks_are_reordered_and_nothing_is_lost() {
        let store = AudioFeatureStore::open_in_memory().unwrap();
        store.put("qobuz:1", &features(120.0, -10.0), 0).unwrap();
        store.put("qobuz:2", &features(170.0, -4.0), 0).unwrap();
        store.put("qobuz:3", &features(121.0, -10.0), 0).unwrap();
        store.put("qobuz:4", &features(171.0, -4.0), 0).unwrap();
        let tracks = vec![
            track(1, "a", None),
            track(2, "b", None),
            track(9, "unanalysed", None),
            track(3, "c", None),
            track(4, "d", None),
        ];
        let ids: Vec<u64> = smooth_tracks(tracks, &store).iter().map(|t| t.id).collect();
        assert_eq!(ids.len(), 5);
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], 3, "121 BPM follows the 120 BPM opener");
        assert_eq!(ids[2], 9, "the unanalysed track keeps its slot");
    }
}
