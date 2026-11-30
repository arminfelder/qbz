//! The pipeline: retrieve, merge, exclude, rank, diversify, resolve.

use std::collections::HashSet;
use std::sync::Arc;

use futures_util::future::join_all;

use crate::candidate::{Candidate, CandidateKey, Seed};
use crate::rank::{rank_all, Ranker};
use crate::rerank::{diversify, DiversityParams};
use crate::retrieve::{merge, Resolver, Retriever};

#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub seeds: Vec<Seed>,
    /// Wanted result size.
    pub count: usize,
    /// Upper bound per retriever.
    pub per_retriever_limit: usize,
}

/// Never recommend these.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Exclusions {
    /// `normalize_artist_key` values (blacklist, dismissed artists).
    pub artist_keys: HashSet<String>,
    /// Tracks the result must not contain (for example just played).
    pub tracks: HashSet<CandidateKey>,
}

impl Exclusions {
    fn excludes(&self, candidate: &Candidate) -> bool {
        self.artist_keys.contains(&candidate.artist_key()) || self.tracks.contains(&candidate.key())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Recommendation<P> {
    pub candidate: Candidate,
    pub score: f32,
    pub playable: P,
}

pub struct Engine {
    retrievers: Vec<Arc<dyn Retriever>>,
    ranker: Box<dyn Ranker>,
    diversity: DiversityParams,
}

impl Engine {
    pub fn new(
        retrievers: Vec<Arc<dyn Retriever>>,
        ranker: Box<dyn Ranker>,
        diversity: DiversityParams,
    ) -> Self {
        Self {
            retrievers,
            ranker,
            diversity,
        }
    }

    /// A failing retriever is logged and skipped; the others still count.
    /// Returns fewer than `request.count` items when too few resolve.
    pub async fn recommend<R: Resolver>(
        &self,
        request: &Request,
        exclusions: &Exclusions,
        resolver: &R,
    ) -> Vec<Recommendation<R::Playable>> {
        let candidates = self.retrieve(request).await;
        let allowed: Vec<Candidate> = candidates
            .into_iter()
            .filter(|candidate| !exclusions.excludes(candidate))
            .collect();
        let ranked = rank_all(self.ranker.as_ref(), allowed);
        let pool_size = ranked.len();
        let ordered = diversify(ranked, pool_size, &self.diversity);
        resolve_in_order(ordered, request.count, resolver).await
    }

    async fn retrieve(&self, request: &Request) -> Vec<Candidate> {
        let calls = self.retrievers.iter().map(|retriever| async move {
            let result = retriever
                .retrieve(&request.seeds, request.per_retriever_limit)
                .await;
            (retriever, result)
        });
        let mut batches = Vec::new();
        for (retriever, result) in join_all(calls).await {
            match result {
                Ok(batch) => batches.push((retriever.signal(), batch)),
                Err(e) => log::warn!("[reco-engine] retriever {} failed: {e}", retriever.name()),
            }
        }
        merge(batches)
    }
}

/// Resolve the best candidates first, in batches of the still missing count,
/// until `count` resolved or the list ends. Output keeps the input order.
async fn resolve_in_order<R: Resolver>(
    ordered: Vec<(Candidate, f32)>,
    count: usize,
    resolver: &R,
) -> Vec<Recommendation<R::Playable>> {
    let mut results = Vec::with_capacity(count);
    let mut remaining = ordered.into_iter();
    while results.len() < count {
        let batch: Vec<(Candidate, f32)> = remaining.by_ref().take(count - results.len()).collect();
        if batch.is_empty() {
            break;
        }
        let resolved = join_all(batch.iter().map(|(candidate, _)| resolver.resolve(candidate))).await;
        for ((candidate, score), playable) in batch.into_iter().zip(resolved) {
            if let Some(playable) = playable {
                results.push(Recommendation {
                    candidate,
                    score,
                    playable,
                });
            }
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;

    use super::*;
    use crate::candidate::Signal;
    use crate::rank::LinearRanker;
    use crate::retrieve::{RetrieveError, Scored};

    struct Fixed {
        signal: Signal,
        items: Vec<(&'static str, &'static str, f32)>,
    }

    #[async_trait]
    impl Retriever for Fixed {
        fn signal(&self) -> Signal {
            self.signal
        }

        fn name(&self) -> &str {
            "fixed"
        }

        async fn retrieve(&self, _: &[Seed], limit: usize) -> Result<Vec<Scored>, RetrieveError> {
            Ok(self
                .items
                .iter()
                .take(limit)
                .map(|(artist, title, score)| Scored {
                    candidate: Candidate::new(*artist, *title),
                    score: *score,
                })
                .collect())
        }
    }

    struct Failing;

    #[async_trait]
    impl Retriever for Failing {
        fn signal(&self) -> Signal {
            Signal::ServiceSuggest
        }

        fn name(&self) -> &str {
            "failing"
        }

        async fn retrieve(&self, _: &[Seed], _: usize) -> Result<Vec<Scored>, RetrieveError> {
            Err(RetrieveError("offline".into()))
        }
    }

    /// Resolves every title except "missing", to the title itself.
    struct ByTitle;

    #[async_trait]
    impl Resolver for ByTitle {
        type Playable = String;

        async fn resolve(&self, candidate: &Candidate) -> Option<String> {
            (candidate.title != "missing").then(|| candidate.title.clone())
        }
    }

    fn engine(retrievers: Vec<Arc<dyn Retriever>>) -> Engine {
        Engine::new(
            retrievers,
            Box::new(LinearRanker::default()),
            DiversityParams {
                lambda: 1.0,
                max_per_artist: 2,
            },
        )
    }

    fn request(count: usize) -> Request {
        Request {
            seeds: Vec::new(),
            count,
            per_retriever_limit: 50,
        }
    }

    fn titles(results: &[Recommendation<String>]) -> Vec<&str> {
        results.iter().map(|r| r.playable.as_str()).collect()
    }

    #[tokio::test]
    async fn agreeing_retrievers_rank_first_and_a_failure_is_skipped() {
        let tags = Fixed {
            signal: Signal::Tags,
            items: vec![("A", "solo", 0.9), ("B", "both", 0.6)],
        };
        let audio = Fixed {
            signal: Signal::Audio,
            items: vec![("b", "BOTH", 0.6)],
        };
        let engine = engine(vec![Arc::new(tags), Arc::new(audio), Arc::new(Failing)]);
        let results = engine.recommend(&request(5), &Exclusions::default(), &ByTitle).await;
        assert_eq!(titles(&results), vec!["both", "solo"]);
    }

    #[tokio::test]
    async fn exclusions_and_unresolvable_candidates_are_dropped_and_backfilled() {
        let tags = Fixed {
            signal: Signal::Tags,
            items: vec![
                ("Blocked", "a", 0.9),
                ("C", "missing", 0.8),
                ("D", "played", 0.7),
                ("E", "kept", 0.6),
                ("F", "backfill", 0.5),
            ],
        };
        let mut exclusions = Exclusions::default();
        exclusions.artist_keys.insert("blocked".into());
        exclusions.tracks.insert(Candidate::new("D", "played").key());
        let engine = engine(vec![Arc::new(tags)]);
        let results = engine.recommend(&request(2), &exclusions, &ByTitle).await;
        assert_eq!(titles(&results), vec!["kept", "backfill"]);
    }

    #[tokio::test]
    async fn no_retrievers_give_an_empty_result() {
        let results = engine(Vec::new())
            .recommend(&request(3), &Exclusions::default(), &ByTitle)
            .await;
        assert!(results.is_empty());
    }
}
