//! Seeded host-side sampling.
//!
//! All random draws come from one ChaCha20 stream (`rand_chacha::ChaCha20Rng`,
//! seeded with `seed_from_u64`, or from OS entropy when no seed is given) on the
//! worker thread, in this order per speech frame: one Fisher-Yates permutation of
//! the 12 codebooks (`SliceRandom::shuffle`), then one uniform `f64` per sampled
//! codebook in reveal order. Logits come from the device, so the same seed gives
//! the same audio on one backend and build, but not across backends or against
//! PyTorch's generator.
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha20Rng;

pub const TOP_K: usize = 128;
pub const PENALTY: f32 = 1.1;

pub struct Sampler {
    rng: ChaCha20Rng,
}
impl Sampler {
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            rng: match seed {
                Some(s) => ChaCha20Rng::seed_from_u64(s),
                None => ChaCha20Rng::from_entropy(),
            },
        }
    }
    pub fn permutation(&mut self) -> [usize; 12] {
        let mut order: [usize; 12] = std::array::from_fn(|i| i);
        order.shuffle(&mut self.rng);
        order
    }
    /// Samples one code from `logits` with the reference warpers: repetition
    /// penalty over the distinct `history` codes, temperature 1, top-k 128
    /// (ties with the k-th score are kept), softmax, then a categorical draw.
    pub fn sample(&mut self, logits: &[f32], history: impl Iterator<Item = u32>) -> u32 {
        let u = self.rng.r#gen::<f64>();
        sample_with(logits, history, u)
    }
}
/// Penalized scores, as `RepetitionPenaltyLogitsProcessor` computes them.
pub fn penalized(logits: &[f32], history: impl Iterator<Item = u32>) -> Vec<f32> {
    let mut scores = logits.to_vec();
    let mut seen = vec![false; scores.len()];
    for id in history {
        let id = id as usize;
        if id < scores.len() && !seen[id] {
            seen[id] = true;
            let s = logits[id];
            scores[id] = if s < 0.0 { s * PENALTY } else { s / PENALTY };
        }
    }
    scores
}
/// Deterministic part of [`Sampler::sample`] given the uniform draw `u` in `[0, 1)`.
pub fn sample_with(logits: &[f32], history: impl Iterator<Item = u32>, u: f64) -> u32 {
    let scores = penalized(logits, history);
    let threshold = kth_largest(&scores, TOP_K);
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = scores
        .iter()
        .map(|&s| {
            if s >= threshold {
                f64::from(s - max).exp()
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let mut target = u * total;
    let mut last = 0;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            last = i;
            if target < w {
                return i as u32;
            }
            target -= w;
        }
    }
    last as u32
}
pub fn kth_largest(scores: &[f32], k: usize) -> f32 {
    let mut sorted = scores.to_vec();
    let k = k.min(sorted.len());
    sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    sorted[k - 1]
}
/// Greedy text decoding with suppressed token IDs.
pub fn argmax(scores: &[f32], suppress: &[usize]) -> u32 {
    let mut best = (0, f32::NEG_INFINITY);
    for (i, &s) in scores.iter().enumerate() {
        if s > best.1 && !suppress.contains(&i) {
            best = (i, s);
        }
    }
    best.0 as u32
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seeded_streams_repeat() {
        let logits: Vec<f32> = (0..2017).map(|i| ((i * 37) % 101) as f32 / 9.0).collect();
        let draw = |seed| {
            let mut s = Sampler::new(Some(seed));
            let order = s.permutation();
            let codes: Vec<u32> = (0..12)
                .map(|_| s.sample(&logits, [1, 2].into_iter()))
                .collect();
            (order, codes)
        };
        assert_eq!(draw(7), draw(7));
        assert_ne!(draw(7), draw(8));
        let (order, _) = draw(3);
        let mut sorted = order;
        sorted.sort();
        assert_eq!(sorted, std::array::from_fn(|i| i));
    }
    #[test]
    fn top_k_and_penalty() {
        let mut logits = vec![-10.0f32; 2017];
        logits[5] = 3.0;
        logits[6] = -1.0;
        let p = penalized(&logits, [5, 5, 6].into_iter());
        assert_eq!(p[5], 3.0 / 1.1);
        assert_eq!(p[6], -1.1);
        // Only the top 128 scores can be drawn; index 5 dominates.
        assert_eq!(sample_with(&logits, std::iter::empty(), 0.5), 5);
        let flat = vec![0.0f32; 2017];
        let picks: Vec<u32> = (0..100)
            .map(|i| sample_with(&flat, std::iter::empty(), i as f64 / 100.0))
            .collect();
        // Ties with the k-th score are kept, as in TopKLogitsWarper.
        assert!(picks.iter().any(|&p| p > 128));
        assert_eq!(argmax(&[1.0, 5.0, 2.0], &[1]), 2);
    }
}
