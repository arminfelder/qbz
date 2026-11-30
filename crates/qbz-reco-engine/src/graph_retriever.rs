//! Retriever: artists close to the seeds in the similarity graph, expanded
//! to their top tracks.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::future::join_all;

use crate::candidate::{Candidate, Seed, Signal};
use crate::graph::{ArtistGraph, GraphParams};
use crate::retrieve::{RetrieveError, Retriever, Scored};

/// Host lookup: an artist's most popular tracks, best first.
#[async_trait]
pub trait ArtistTracks: Send + Sync {
    async fn top_tracks(&self, artist_name: &str, limit: usize)
        -> Result<Vec<Candidate>, RetrieveError>;
}

pub struct GraphRetriever<T> {
    graph: Arc<ArtistGraph>,
    /// Display name per artist key, used for the track lookup.
    names: Arc<HashMap<String, String>>,
    tracks: T,
    params: GraphParams,
    /// How many of the closest artists to expand.
    pub artists: usize,
    pub tracks_per_artist: usize,
}

/// Score loss per position in an artist's top-track list.
const TRACK_POSITION_DECAY: f32 = 0.85;

impl<T: ArtistTracks> GraphRetriever<T> {
    pub fn new(
        graph: Arc<ArtistGraph>,
        names: Arc<HashMap<String, String>>,
        tracks: T,
        params: GraphParams,
    ) -> Self {
        Self {
            graph,
            names,
            tracks,
            params,
            artists: 20,
            tracks_per_artist: 3,
        }
    }

    /// Closest named artists with scores scaled so the best is 1.0.
    fn closest_artists(&self, seeds: &[Seed]) -> Vec<(String, f32)> {
        let seed_keys: Vec<(String, f32)> = seeds
            .iter()
            .map(|seed| (qbz_text_utils::artist_key::normalize_artist_key(&seed.artist), seed.weight))
            .collect();
        let ranked = self.graph.personalized_pagerank(&seed_keys, &self.params);
        let best = ranked.first().map(|(_, score)| *score).unwrap_or(0.0);
        if !(best > 0.0) {
            return Vec::new();
        }
        ranked
            .into_iter()
            .filter_map(|(key, score)| self.names.get(&key).map(|name| (name.clone(), score / best)))
            .take(self.artists)
            .collect()
    }
}

#[async_trait]
impl<T: ArtistTracks> Retriever for GraphRetriever<T> {
    fn signal(&self) -> Signal {
        Signal::ArtistGraph
    }

    fn name(&self) -> &str {
        "artist-graph"
    }

    /// A failing artist lookup is logged and skipped.
    async fn retrieve(&self, seeds: &[Seed], limit: usize) -> Result<Vec<Scored>, RetrieveError> {
        let artists = self.closest_artists(seeds);
        let lookups = artists
            .iter()
            .map(|(name, _)| self.tracks.top_tracks(name, self.tracks_per_artist));
        let mut scored = Vec::new();
        for ((name, artist_score), result) in artists.iter().zip(join_all(lookups).await) {
            let tracks = match result {
                Ok(tracks) => tracks,
                Err(e) => {
                    log::warn!("[reco-engine] top tracks for {name} failed: {e}");
                    continue;
                }
            };
            for (position, candidate) in tracks.into_iter().take(self.tracks_per_artist).enumerate() {
                let score = artist_score * TRACK_POSITION_DECAY.powi(position as i32);
                scored.push(Scored { candidate, score });
            }
        }
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(limit);
        Ok(scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Edge, EdgeSource};

    struct FakeTracks;

    #[async_trait]
    impl ArtistTracks for FakeTracks {
        async fn top_tracks(&self, artist: &str, limit: usize) -> Result<Vec<Candidate>, RetrieveError> {
            if artist == "Broken" {
                return Err(RetrieveError("lookup failed".into()));
            }
            Ok((1..=limit).map(|n| Candidate::new(artist, format!("Hit {n}"))).collect())
        }
    }

    fn retriever(edges: &[(&str, &str, f32)]) -> GraphRetriever<FakeTracks> {
        let params = GraphParams::default();
        let edges: Vec<Edge> = edges
            .iter()
            .map(|(from, to, weight)| Edge {
                from: from.to_string(),
                to: to.to_string(),
                source: EdgeSource::LastFm,
                weight: *weight,
            })
            .collect();
        let graph = ArtistGraph::build(&edges, &params);
        let names = ["seed", "near", "far", "broken"]
            .iter()
            .map(|key| {
                let mut name = key.to_string();
                name[..1].make_ascii_uppercase();
                (key.to_string(), name)
            })
            .collect();
        GraphRetriever::new(Arc::new(graph), Arc::new(names), FakeTracks, params)
    }

    fn seed(artist: &str) -> Seed {
        Seed {
            artist: artist.into(),
            title: None,
            isrc: None,
            weight: 1.0,
        }
    }

    #[tokio::test]
    async fn closer_artists_and_earlier_tracks_score_higher() {
        let r = retriever(&[("seed", "near", 1.0), ("near", "far", 1.0)]);
        let scored = r.retrieve(&[seed("SEED")], 10).await.unwrap();
        assert_eq!(scored.len(), 6);
        assert_eq!(scored[0].candidate.artist, "Near");
        assert_eq!(scored[0].candidate.title, "Hit 1");
        assert_eq!(scored[0].score, 1.0);
        assert!(scored[1].score < scored[0].score);
        assert_eq!(scored.last().unwrap().candidate.artist, "Far");
    }

    #[tokio::test]
    async fn a_failing_lookup_is_skipped_and_the_limit_holds() {
        let r = retriever(&[("seed", "broken", 1.0), ("seed", "near", 0.5)]);
        let scored = r.retrieve(&[seed("Seed")], 2).await.unwrap();
        assert_eq!(scored.len(), 2);
        assert!(scored.iter().all(|s| s.candidate.artist == "Near"));
    }

    #[tokio::test]
    async fn unknown_seeds_give_no_candidates() {
        let r = retriever(&[("seed", "near", 1.0)]);
        assert!(r.retrieve(&[seed("Nobody")], 10).await.unwrap().is_empty());
    }
}
