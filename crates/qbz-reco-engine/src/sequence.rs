//! Transition-aware ordering of a mix.
//!
//! Neighbouring tracks should flow: similar tempo (or half / double),
//! small loudness steps, related keys, similar brightness, and not the same
//! artist twice in a row. Tracks without features keep their position;
//! tracks with features are reordered among the positions they occupy.

/// What the sequencer needs from audio analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SequenceFeatures {
    pub bpm: Option<f32>,
    pub loudness_lufs: Option<f32>,
    pub brightness_hz: Option<f32>,
    /// Tonic pitch class (C = 0) and minor flag.
    pub key: Option<(u8, bool)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SequenceItem {
    /// `normalize_artist_key` value.
    pub artist_key: String,
    pub features: Option<SequenceFeatures>,
}

/// Cost of a missing measurement: neither good nor bad.
const UNKNOWN: f32 = 0.5;
const TEMPO_WEIGHT: f32 = 1.0;
const LOUDNESS_WEIGHT: f32 = 0.7;
const KEY_WEIGHT: f32 = 0.5;
const BRIGHTNESS_WEIGHT: f32 = 0.3;
const SAME_ARTIST_PENALTY: f32 = 2.0;
/// A loudness step of this many LU costs 1.0.
const LOUDNESS_STEP_LU: f32 = 6.0;
const TWO_OPT_ROUNDS: usize = 20;

/// Cost of playing `b` right after `a`. 0.0 is a perfect transition.
pub fn transition_cost(a: &SequenceItem, b: &SequenceItem) -> f32 {
    let artist = if a.artist_key == b.artist_key && !a.artist_key.is_empty() {
        SAME_ARTIST_PENALTY
    } else {
        0.0
    };
    let (Some(fa), Some(fb)) = (a.features, b.features) else {
        return artist + UNKNOWN;
    };
    artist
        + TEMPO_WEIGHT * pair_cost(fa.bpm, fb.bpm, tempo_cost)
        + LOUDNESS_WEIGHT * pair_cost(fa.loudness_lufs, fb.loudness_lufs, |x, y| {
            ((x - y).abs() / LOUDNESS_STEP_LU).min(1.0)
        })
        + KEY_WEIGHT * pair_cost(fa.key, fb.key, key_cost)
        + BRIGHTNESS_WEIGHT * pair_cost(fa.brightness_hz, fb.brightness_hz, |x, y| {
            (x.max(1.0) / y.max(1.0)).log2().abs().min(1.0)
        })
}

fn pair_cost<T: Copy>(a: Option<T>, b: Option<T>, cost: impl Fn(T, T) -> f32) -> f32 {
    match (a, b) {
        (Some(a), Some(b)) => cost(a, b),
        _ => UNKNOWN,
    }
}

/// Distance in octaves after folding half and double tempo, 0.0..=1.0.
/// 120 -> 60 or 240 costs nothing; 120 -> 170 about 0.5.
fn tempo_cost(a: f32, b: f32) -> f32 {
    if !(a > 0.0 && b > 0.0) {
        return UNKNOWN;
    }
    let octaves = (b / a).log2();
    let folded = (octaves - octaves.round()).abs();
    (folded * 2.0).min(1.0)
}

/// Camelot wheel number 1..=12 (C major = 8, A minor = 8).
fn camelot_number(tonic: u8, minor: bool) -> u8 {
    let major_tonic = if minor { (tonic + 3) % 12 } else { tonic % 12 };
    let fifths = (major_tonic * 7) % 12;
    (fifths + 7) % 12 + 1
}

/// 0.0 same key; relative major/minor or one step on the wheel is close.
fn key_cost(a: (u8, bool), b: (u8, bool)) -> f32 {
    let (na, nb) = (camelot_number(a.0, a.1), camelot_number(b.0, b.1));
    let around = na.abs_diff(nb);
    let steps = around.min(12 - around);
    let mode_change = u8::from(a.1 != b.1);
    (f32::from(steps + mode_change) / 6.0).min(1.0)
}

/// A permutation of `items` (indices into it) with smoother transitions.
/// Items without features stay where they are. The first featured item
/// stays first among the featured ones, so the mix still opens with its
/// top pick.
pub fn smooth_order(items: &[SequenceItem]) -> Vec<usize> {
    let movable: Vec<usize> = (0..items.len()).filter(|i| items[*i].features.is_some()).collect();
    let mut order: Vec<usize> = (0..items.len()).collect();
    if movable.len() < 3 {
        return order;
    }
    let mut path = greedy_path(items, &movable);
    improve_two_opt(items, &mut path);
    for (slot, item) in movable.iter().zip(path) {
        order[*slot] = item;
    }
    order
}

fn greedy_path(items: &[SequenceItem], movable: &[usize]) -> Vec<usize> {
    let mut remaining: Vec<usize> = movable[1..].to_vec();
    let mut path = vec![movable[0]];
    while !remaining.is_empty() {
        let last = &items[*path.last().expect("path starts non-empty")];
        let (position, _) = remaining
            .iter()
            .enumerate()
            .map(|(position, index)| (position, transition_cost(last, &items[*index])))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("remaining is non-empty");
        path.push(remaining.remove(position));
    }
    path
}

/// Open-path 2-opt: reverse a segment when that lowers the total cost.
/// Position 0 is fixed.
fn improve_two_opt(items: &[SequenceItem], path: &mut [usize]) {
    let cost = |a: usize, b: usize| transition_cost(&items[a], &items[b]);
    for _ in 0..TWO_OPT_ROUNDS {
        let mut improved = false;
        for i in 1..path.len() - 1 {
            for j in i + 1..path.len() {
                let before = cost(path[i - 1], path[i])
                    + if j + 1 < path.len() { cost(path[j], path[j + 1]) } else { 0.0 };
                let after = cost(path[i - 1], path[j])
                    + if j + 1 < path.len() { cost(path[i], path[j + 1]) } else { 0.0 };
                if after + 1e-6 < before {
                    path[i..=j].reverse();
                    improved = true;
                }
            }
        }
        if !improved {
            return;
        }
    }
}

/// Sum of all neighbour costs, for tests and diagnostics.
pub fn total_cost(items: &[SequenceItem], order: &[usize]) -> f32 {
    order
        .windows(2)
        .map(|pair| transition_cost(&items[pair[0]], &items[pair[1]]))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(artist: &str, bpm: f32, lufs: f32, key: (u8, bool)) -> SequenceItem {
        SequenceItem {
            artist_key: artist.into(),
            features: Some(SequenceFeatures {
                bpm: Some(bpm),
                loudness_lufs: Some(lufs),
                brightness_hz: Some(2_000.0),
                key: Some(key),
            }),
        }
    }

    fn bare(artist: &str) -> SequenceItem {
        SequenceItem {
            artist_key: artist.into(),
            features: None,
        }
    }

    #[test]
    fn camelot_numbers_match_the_wheel() {
        assert_eq!(camelot_number(0, false), 8); // C major 8B
        assert_eq!(camelot_number(9, true), 8); // A minor 8A
        assert_eq!(camelot_number(7, false), 9); // G major 9B
        assert_eq!(camelot_number(11, false), 1); // B major 1B
        assert_eq!(camelot_number(5, false), 7); // F major 7B
    }

    #[test]
    fn key_cost_prefers_related_keys() {
        let c_major = (0, false);
        assert_eq!(key_cost(c_major, c_major), 0.0);
        let relative = key_cost(c_major, (9, true));
        let fifth = key_cost(c_major, (7, false));
        let tritone = key_cost(c_major, (6, false));
        assert!(relative < tritone && fifth < tritone);
    }

    #[test]
    fn half_and_double_tempo_are_compatible() {
        assert!(tempo_cost(120.0, 60.0) < 0.01);
        assert!(tempo_cost(120.0, 240.0) < 0.01);
        assert!(tempo_cost(120.0, 124.0) < tempo_cost(120.0, 160.0));
    }

    #[test]
    fn same_artist_neighbours_cost_more() {
        let a = item("x", 120.0, -10.0, (0, false));
        let b = item("x", 120.0, -10.0, (0, false));
        let c = item("y", 120.0, -10.0, (0, false));
        assert!(transition_cost(&a, &b) > transition_cost(&a, &c));
    }

    #[test]
    fn ordering_lowers_the_total_cost_and_keeps_the_opener() {
        let items = vec![
            item("a", 120.0, -10.0, (0, false)),
            item("b", 170.0, -4.0, (6, false)),
            item("c", 122.0, -10.5, (7, false)),
            item("d", 168.0, -5.0, (1, false)),
            item("e", 124.0, -11.0, (9, true)),
            item("f", 172.0, -4.5, (6, false)),
        ];
        let original: Vec<usize> = (0..items.len()).collect();
        let order = smooth_order(&items);
        assert_eq!(order[0], 0);
        assert!(total_cost(&items, &order) < total_cost(&items, &original));
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(sorted, original, "not a permutation");
    }

    #[test]
    fn tracks_without_features_keep_their_slots() {
        let items = vec![
            item("a", 120.0, -10.0, (0, false)),
            bare("unknown 1"),
            item("b", 170.0, -4.0, (6, false)),
            item("c", 121.0, -10.0, (0, false)),
            bare("unknown 2"),
            item("d", 171.0, -4.0, (6, false)),
        ];
        let order = smooth_order(&items);
        assert_eq!(order[1], 1);
        assert_eq!(order[4], 4);
        assert_eq!(order[0], 0);
        // The 121 BPM track moves next to the 120 BPM opener.
        assert_eq!(order[2], 3);
    }

    #[test]
    fn short_lists_are_left_alone() {
        let items = vec![item("a", 120.0, -10.0, (0, false)), item("b", 60.0, -3.0, (6, true))];
        assert_eq!(smooth_order(&items), vec![0, 1]);
        assert!(smooth_order(&[]).is_empty());
    }
}
