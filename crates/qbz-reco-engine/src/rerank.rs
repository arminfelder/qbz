//! Diversity: maximal marginal relevance (MMR) over artists.

use std::collections::HashMap;

use crate::candidate::Candidate;

#[derive(Debug, Clone, PartialEq)]
pub struct DiversityParams {
    /// 1.0 = relevance only, 0.0 = diversity only.
    pub lambda: f32,
    /// Hard cap per artist in one result list.
    pub max_per_artist: usize,
}

impl Default for DiversityParams {
    fn default() -> Self {
        Self {
            lambda: 0.7,
            max_per_artist: 2,
        }
    }
}

/// Pick up to `count` candidates from `ranked` (best first). Each step takes
/// the candidate with the best `lambda * relevance - (1 - lambda) * penalty`,
/// where the penalty is the share of already picked items by the same artist.
pub fn diversify(
    ranked: Vec<(Candidate, f32)>,
    count: usize,
    params: &DiversityParams,
) -> Vec<(Candidate, f32)> {
    let mut pool = ranked;
    let mut picked: Vec<(Candidate, f32)> = Vec::with_capacity(count.min(pool.len()));
    let mut per_artist: HashMap<String, usize> = HashMap::new();
    while picked.len() < count {
        let Some(position) = best_next(&pool, &per_artist, picked.len(), params) else {
            break;
        };
        let chosen = pool.remove(position);
        *per_artist.entry(chosen.0.artist_key()).or_insert(0) += 1;
        picked.push(chosen);
    }
    picked
}

fn best_next(
    pool: &[(Candidate, f32)],
    per_artist: &HashMap<String, usize>,
    picked_count: usize,
    params: &DiversityParams,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (position, (candidate, relevance)) in pool.iter().enumerate() {
        let same_artist = per_artist.get(&candidate.artist_key()).copied().unwrap_or(0);
        if same_artist >= params.max_per_artist {
            continue;
        }
        let penalty = if picked_count == 0 {
            0.0
        } else {
            same_artist as f32 / picked_count as f32
        };
        let value = params.lambda * relevance - (1.0 - params.lambda) * penalty;
        // Strictly greater: on a tie the earlier, better-ranked item wins.
        if best.is_none_or(|(_, best_value)| value > best_value) {
            best = Some((position, value));
        }
    }
    best.map(|(position, _)| position)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(artist: &str, title: &str, score: f32) -> (Candidate, f32) {
        (Candidate::new(artist, title), score)
    }

    fn artists(list: &[(Candidate, f32)]) -> Vec<&str> {
        list.iter().map(|(c, _)| c.artist.as_str()).collect()
    }

    #[test]
    fn the_artist_cap_holds() {
        let ranked = vec![
            item("A", "1", 0.9),
            item("A", "2", 0.89),
            item("A", "3", 0.88),
            item("B", "1", 0.1),
        ];
        let params = DiversityParams {
            lambda: 1.0,
            max_per_artist: 2,
        };
        assert_eq!(artists(&diversify(ranked, 4, &params)), vec!["A", "A", "B"]);
    }

    #[test]
    fn diversity_pulls_another_artist_forward() {
        let ranked = vec![item("A", "1", 0.9), item("A", "2", 0.85), item("B", "1", 0.7)];
        let params = DiversityParams {
            lambda: 0.5,
            max_per_artist: 5,
        };
        assert_eq!(artists(&diversify(ranked, 3, &params)), vec!["A", "B", "A"]);
    }

    #[test]
    fn relevance_only_keeps_the_ranked_order() {
        let ranked = vec![item("A", "1", 0.9), item("A", "2", 0.85), item("B", "1", 0.7)];
        let params = DiversityParams {
            lambda: 1.0,
            max_per_artist: 5,
        };
        assert_eq!(artists(&diversify(ranked, 3, &params)), vec!["A", "A", "B"]);
    }
}
