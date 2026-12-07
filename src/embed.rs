use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

const EMBED_URL: &str = "http://localhost:11434/v1/embeddings";
pub const EMBED_MODEL: &str = "nomic-embed-text";

#[derive(Serialize)]
struct EmbedRequest {
    model: String,
    input: Vec<String>,
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<Embedding>,
}

#[derive(Deserialize)]
struct Embedding {
    embedding: Vec<f32>,
    index: usize,
}

pub async fn embed(texts: &[String]) -> Result<Vec<Vec<f32>>> {
    let client = reqwest::Client::new();
    let body = EmbedRequest {
        model: EMBED_MODEL.to_string(),
        input: texts.to_vec(),
    };

    let resp: EmbedResponse = client
        .post(EMBED_URL)
        .json(&body)
        .send()
        .await
        .context("embedding request failed (is Ollama running?)")?
        .error_for_status()
        .context("embedding API returned an error")?
        .json()
        .await
        .context("failed to parse embedding response")?;

    // the API may return embeddings out of order — index tells us the original position
    let mut pairs: Vec<(usize, Vec<f32>)> =
        resp.data.into_iter().map(|d| (d.index, d.embedding)).collect();
    pairs.sort_by_key(|(i, _)| *i);
    Ok(pairs.into_iter().map(|(_, e)| e).collect())
}