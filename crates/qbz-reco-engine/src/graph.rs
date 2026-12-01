//! Artist similarity graph and personalized PageRank over it.

use std::collections::{BTreeMap, HashMap};

/// Where a similarity edge comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeSource {
    LastFm,
    MusicBrainz,
    Tags,
    Qobuz,
    CoPlay,
}

/// ONE list, read in both directions: `as_str` and `parse` cannot drift.
const EDGE_SOURCES: &[(EdgeSource, &str)] = &[
    (EdgeSource::LastFm, "lastfm"),
    (EdgeSource::MusicBrainz, "musicbrainz"),
    (EdgeSource::Tags, "tags"),
    (EdgeSource::Qobuz, "qobuz"),
    (EdgeSource::CoPlay, "coplay"),
];

impl EdgeSource {
    pub fn as_str(self) -> &'static str {
        EDGE_SOURCES
            .iter()
            .find(|(source, _)| *source == self)
            .map(|(_, word)| *word)
            .expect("every EdgeSource is in EDGE_SOURCES")
    }

    pub fn parse(word: &str) -> Option<Self> {
        EDGE_SOURCES
            .iter()
            .find(|(_, w)| *w == word)
            .map(|(source, _)| *source)
    }

    pub fn all() -> impl Iterator<Item = EdgeSource> {
        EDGE_SOURCES.iter().map(|(source, _)| *source)
    }
}

/// One directed edge between artist keys (`normalize_artist_key` values).
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub from: String,
    pub to: String,
    pub source: EdgeSource,
    /// 0.0..=1.0 as reported by the source.
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GraphParams {
    /// Multiplier per source. A missing source counts 0.0.
    pub source_weights: BTreeMap<EdgeSource, f32>,
    /// Probability to jump back to a seed on each step.
    pub restart: f32,
    pub iterations: usize,
}

impl Default for GraphParams {
    fn default() -> Self {
        Self {
            source_weights: BTreeMap::from([
                (EdgeSource::LastFm, 1.0),
                (EdgeSource::CoPlay, 0.8),
                (EdgeSource::MusicBrainz, 0.7),
                (EdgeSource::Tags, 0.5),
                (EdgeSource::Qobuz, 0.3),
            ]),
            restart: 0.15,
            iterations: 30,
        }
    }
}

/// Immutable adjacency lists with merged, row-normalized weights.
#[derive(Debug, Clone, Default)]
pub struct ArtistGraph {
    keys: Vec<String>,
    index: HashMap<String, usize>,
    /// Outgoing `(target, probability)`; each non-empty row sums to 1.
    out: Vec<Vec<(usize, f32)>>,
}

impl ArtistGraph {
    /// Parallel edges (same pair, several sources) add up after the source
    /// multiplier. Self-loops and non-positive weights are dropped.
    pub fn build(edges: &[Edge], params: &GraphParams) -> Self {
        let mut graph = Self::default();
        let mut merged: HashMap<(usize, usize), f32> = HashMap::new();
        for edge in edges {
            let multiplier = params.source_weights.get(&edge.source).copied().unwrap_or(0.0);
            let weight = edge.weight.clamp(0.0, 1.0) * multiplier;
            if edge.from == edge.to || !(weight > 0.0) {
                continue;
            }
            let from = graph.node(&edge.from);
            let to = graph.node(&edge.to);
            *merged.entry((from, to)).or_insert(0.0) += weight;
        }
        graph.out = vec![Vec::new(); graph.keys.len()];
        for ((from, to), weight) in merged {
            graph.out[from].push((to, weight));
        }
        for row in &mut graph.out {
            row.sort_by_key(|(to, _)| *to);
            let total: f32 = row.iter().map(|(_, w)| w).sum();
            for (_, weight) in row.iter_mut() {
                *weight /= total;
            }
        }
        graph
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Artists ranked by closeness to the weighted seeds, best first.
    /// Seeds unknown to the graph are ignored; seeds themselves are left out.
    /// The scores sum to at most 1.0.
    pub fn personalized_pagerank(
        &self,
        seeds: &[(String, f32)],
        params: &GraphParams,
    ) -> Vec<(String, f32)> {
        let Some(restart_vector) = self.restart_vector(seeds) else {
            return Vec::new();
        };
        let mut rank = restart_vector.clone();
        for _ in 0..params.iterations {
            rank = self.step(&rank, &restart_vector, params.restart);
        }
        let mut ranked: Vec<(String, f32)> = rank
            .into_iter()
            .enumerate()
            .filter(|(node, score)| restart_vector[*node] == 0.0 && *score > 0.0)
            .map(|(node, score)| (self.keys[node].clone(), score))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked
    }

    fn node(&mut self, key: &str) -> usize {
        if let Some(&node) = self.index.get(key) {
            return node;
        }
        let node = self.keys.len();
        self.keys.push(key.to_string());
        self.index.insert(key.to_string(), node);
        node
    }

    /// `None` when no seed is in the graph with a positive weight.
    fn restart_vector(&self, seeds: &[(String, f32)]) -> Option<Vec<f32>> {
        let mut vector = vec![0.0; self.keys.len()];
        for (key, weight) in seeds {
            let Some(&node) = self.index.get(key) else {
                continue;
            };
            if *weight > 0.0 {
                vector[node] += weight;
            }
        }
        let total: f32 = vector.iter().sum();
        if !(total > 0.0) {
            return None;
        }
        vector.iter_mut().for_each(|v| *v /= total);
        Some(vector)
    }

    /// One power-iteration step. Mass on a node without out-edges returns to
    /// the seeds, so the total stays 1.
    fn step(&self, rank: &[f32], restart_vector: &[f32], restart: f32) -> Vec<f32> {
        let walk = 1.0 - restart;
        let mut next: Vec<f32> = restart_vector.iter().map(|p| restart * p).collect();
        let mut dangling = 0.0;
        for (node, mass) in rank.iter().enumerate() {
            if self.out[node].is_empty() {
                dangling += mass;
                continue;
            }
            for (to, probability) in &self.out[node] {
                next[*to] += walk * mass * probability;
            }
        }
        for (node, p) in restart_vector.iter().enumerate() {
            next[node] += walk * dangling * p;
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(from: &str, to: &str, source: EdgeSource, weight: f32) -> Edge {
        Edge {
            from: from.into(),
            to: to.into(),
            source,
            weight,
        }
    }

    fn seeds(list: &[(&str, f32)]) -> Vec<(String, f32)> {
        list.iter().map(|(k, w)| (k.to_string(), *w)).collect()
    }

    fn keys(ranked: &[(String, f32)]) -> Vec<&str> {
        ranked.iter().map(|(k, _)| k.as_str()).collect()
    }

    #[test]
    fn source_words_round_trip() {
        for source in EdgeSource::all() {
            assert_eq!(EdgeSource::parse(source.as_str()), Some(source));
        }
        assert_eq!(EdgeSource::parse("nope"), None);
    }

    #[test]
    fn direct_neighbours_outrank_two_hop_artists() {
        let params = GraphParams::default();
        let graph = ArtistGraph::build(
            &[
                edge("seed", "near", EdgeSource::LastFm, 1.0),
                edge("near", "far", EdgeSource::LastFm, 1.0),
            ],
            &params,
        );
        let ranked = graph.personalized_pagerank(&seeds(&[("seed", 1.0)]), &params);
        assert_eq!(keys(&ranked), vec!["near", "far"]);
    }

    #[test]
    fn stronger_edges_win_and_sources_add_up() {
        let params = GraphParams::default();
        let graph = ArtistGraph::build(
            &[
                edge("seed", "weak", EdgeSource::LastFm, 0.5),
                edge("seed", "agreed", EdgeSource::LastFm, 0.4),
                edge("seed", "agreed", EdgeSource::MusicBrainz, 0.4),
            ],
            &params,
        );
        let ranked = graph.personalized_pagerank(&seeds(&[("seed", 1.0)]), &params);
        assert_eq!(keys(&ranked), vec!["agreed", "weak"]);
    }

    #[test]
    fn an_artist_close_to_two_seeds_beats_one_close_to_one() {
        let params = GraphParams::default();
        let graph = ArtistGraph::build(
            &[
                edge("a", "shared", EdgeSource::LastFm, 0.5),
                edge("b", "shared", EdgeSource::LastFm, 0.5),
                edge("a", "only_a", EdgeSource::LastFm, 0.5),
            ],
            &params,
        );
        let ranked = graph.personalized_pagerank(&seeds(&[("a", 1.0), ("b", 1.0)]), &params);
        assert_eq!(ranked[0].0, "shared");
    }

    #[test]
    fn seeds_are_excluded_and_unknown_seeds_give_nothing() {
        let params = GraphParams::default();
        let graph = ArtistGraph::build(&[edge("a", "b", EdgeSource::LastFm, 1.0)], &params);
        let ranked = graph.personalized_pagerank(&seeds(&[("a", 1.0)]), &params);
        assert_eq!(keys(&ranked), vec!["b"]);
        assert!(graph
            .personalized_pagerank(&seeds(&[("ghost", 1.0)]), &params)
            .is_empty());
    }

    #[test]
    fn zero_weight_sources_and_self_loops_are_dropped() {
        let mut params = GraphParams::default();
        params.source_weights.insert(EdgeSource::Qobuz, 0.0);
        let graph = ArtistGraph::build(
            &[
                edge("a", "a", EdgeSource::LastFm, 1.0),
                edge("a", "b", EdgeSource::Qobuz, 1.0),
            ],
            &params,
        );
        assert!(graph.is_empty());
    }

    #[test]
    fn total_score_stays_at_most_one() {
        let params = GraphParams::default();
        let graph = ArtistGraph::build(
            &[
                edge("a", "b", EdgeSource::LastFm, 1.0),
                edge("b", "c", EdgeSource::LastFm, 1.0),
                edge("c", "a", EdgeSource::LastFm, 1.0),
                edge("c", "dead_end", EdgeSource::LastFm, 1.0),
            ],
            &params,
        );
        let ranked = graph.personalized_pagerank(&seeds(&[("a", 1.0)]), &params);
        let total: f32 = ranked.iter().map(|(_, s)| s).sum();
        assert!(total <= 1.0 + 1e-5, "{total}");
    }
}
