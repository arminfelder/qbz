//! Deterministic weighted sampling without replacement.

/// Pick up to `count` distinct items. An item with weight `w` is more likely
/// to be picked than an item with a smaller weight.
/// Items with a weight that is not finite and positive are never picked.
/// The same `seed` and input always give the same result.
pub fn weighted_pick<T: Clone>(items: &[(T, f64)], count: usize, seed: u64) -> Vec<T> {
    let mut state = seed;
    let mut keyed: Vec<(f64, usize)> = Vec::with_capacity(items.len());
    for (index, (_, weight)) in items.iter().enumerate() {
        let uniform = unit_interval(splitmix64(&mut state));
        if !(weight.is_finite() && *weight > 0.0) {
            continue;
        }
        // Efraimidis-Spirakis: the largest u^(1/w) keys form a weighted sample.
        keyed.push((uniform.ln() / weight, index));
    }
    keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    keyed
        .into_iter()
        .take(count)
        .map(|(_, index)| items[index].0.clone())
        .collect()
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Maps to (0, 1]. Zero is excluded because the caller takes its logarithm.
fn unit_interval(bits: u64) -> f64 {
    ((bits >> 11) + 1) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_result() {
        let items = vec![("a", 1.0), ("b", 2.0), ("c", 3.0), ("d", 4.0)];
        assert_eq!(weighted_pick(&items, 3, 7), weighted_pick(&items, 3, 7));
    }

    #[test]
    fn picks_are_distinct_and_bounded() {
        let items = vec![("a", 1.0), ("b", 1.0), ("c", 1.0)];
        let mut picked = weighted_pick(&items, 10, 1);
        assert_eq!(picked.len(), 3);
        picked.sort();
        picked.dedup();
        assert_eq!(picked.len(), 3);
    }

    #[test]
    fn non_positive_and_nan_weights_are_never_picked() {
        let items = vec![("zero", 0.0), ("neg", -1.0), ("nan", f64::NAN), ("ok", 0.1)];
        for seed in 0..50 {
            assert_eq!(weighted_pick(&items, 4, seed), vec!["ok"]);
        }
    }

    #[test]
    fn heavier_items_win_more_often() {
        let items = vec![("light", 1.0), ("heavy", 9.0)];
        let heavy_first = (0..1_000)
            .filter(|seed| weighted_pick(&items, 1, *seed) == vec!["heavy"])
            .count();
        assert!(heavy_first > 800, "heavy first {heavy_first} / 1000");
    }
}
