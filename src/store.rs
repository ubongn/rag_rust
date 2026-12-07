use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct Entry {
    pub text: String,
    pub source: String, // NEW — which file this chunk came from
    pub vector: Vec<f32>,
}

/// One search result — named fields, borrowed from the store (no copying).
#[derive(Debug, Clone, Copy)]
pub struct SearchHit<'a> {
    pub index: usize,
    pub score: f32,
    pub text: &'a str,
    pub source: &'a str,
}

#[derive(Serialize, Deserialize, Default)]
pub struct VectorStore {
    pub entries: Vec<Entry>,
}

impl VectorStore {
    pub fn add(&mut self, text: String, source: String, vector: Vec<f32>) {
        self.entries.push(Entry { text, source, vector });
    }

    /// Persist to JSON — serde gives us a database file for free
    pub fn save(&self, path: &str) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Load an existing index (or start fresh with unwrap_or_default)
    pub fn load(path: &str) -> Result<Self> {
        let json = std::fs::read_to_string(path)
            .with_context(|| format!("no index at `{path}` — run `rag index` first"))?;
        Ok(serde_json::from_str(&json)?)
    }

    /// Brute-force search: score every entry, sort, take the best
    pub fn search(&self, query: &[f32], top: usize) -> Vec<SearchHit<'_>> {
        let mut scored: Vec<SearchHit> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| SearchHit {
                index: i,
                score: cosine(query, &e.vector),
                text: e.text.as_str(),
                source: e.source.as_str(),
            })
            .collect();
        scored.sort_by(|a, b| b.score.total_cmp(&a.score)); // highest score first
        scored.truncate(top);
        scored
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_vectors_score_one() {
        let v = vec![1.0, 2.0, 3.0];
        assert!((cosine(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn unrelated_vectors_score_zero() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        assert!(cosine(&a, &b).abs() < 1e-6);
    }

    #[test]
    fn opposite_vectors_score_minus_one() {
        let a = vec![1.0, 0.0];
        let b = vec![-1.0, 0.0];
        assert!((cosine(&a, &b) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn scale_invariant() {
        let a = vec![1.0, 2.0];
        let b = vec![10.0, 20.0]; // same direction, bigger magnitude
        assert!((cosine(&a, &b) - 1.0).abs() < 1e-6);
    }

    // NEW — verifies chunks carry their source file through search
    #[test]
    fn search_returns_sources() {
        let mut store = VectorStore::default();
        store.add("cats drink water".into(), "pets.md".into(), vec![1.0, 0.0]);
        store.add("rust owns memory".into(), "rust.md".into(), vec![0.0, 1.0]);

        let hits = store.search(&[1.0, 0.0], 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source, "pets.md");
        assert_eq!(hits[0].text, "cats drink water");
    }
}
