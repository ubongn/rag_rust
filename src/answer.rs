use crate::store::SearchHit;
use anyhow::Result;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::io::Write;

const API_URL: &str = "http://localhost:11434/v1/chat/completions";
const CHAT_MODEL: &str = "llama3.2:3b";

#[derive(Serialize, Deserialize, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

// ---------- request / response types ----------

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    stream: bool,
}

#[derive(Deserialize)]
struct ChatChunk {
    choices: Vec<ChunkChoice>,
}

#[derive(Deserialize)]
struct ChunkChoice {
    delta: Delta,
}

#[derive(Deserialize)]
struct Delta {
    content: Option<String>, // first chunk has content: null — Option handles it
}

// ---------- build the grounded prompt ----------

pub fn build_messages(question: &str, hits: &[SearchHit<'_>]) -> Vec<Message> {
    let mut context = String::new();
    for (rank, hit) in hits.iter().enumerate() {
        context.push_str(&format!(
            "[{}] (from {})\n{}\n\n",
            rank + 1,
            hit.source,
            hit.text
        ));
    }

    let system = "You are a precise assistant. Answer ONLY from the provided context. \
                  If the answer is not in the context, reply exactly: \
                  'I don't know — that is not in my documents.' \
                  Cite sources as [1], [2] matching the numbered context blocks.";

    vec![
        Message { role: "system".into(), content: system.into() },
        Message {
            role: "user".into(),
            content: format!("Context:\n{context}\n\nQuestion: {question}"),
        },
    ]
}

// ---------- streaming answer ----------

/// Streams tokens to the terminal as they arrive; returns the full answer.
pub async fn stream_answer(messages: &[Message]) -> Result<String> {
    let client = reqwest::Client::new();
    let resp = client
        .post(API_URL)
        .json(&ChatRequest { model: CHAT_MODEL, messages, stream: true })
        .send()
        .await?
        .error_for_status()?;

    let mut stream = resp.bytes_stream();
    let mut buffer: Vec<u8> = Vec::new();
    let mut full = String::new();

    while let Some(item) = stream.next().await {
        let bytes = item?;
        buffer.extend_from_slice(&bytes);

        while let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buffer.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim_end();

            let Some(data) = line.strip_prefix("data: ") else { continue };

            if data.trim() == "[DONE]" {
                return Ok(full);
            }

            let chunk: ChatChunk = match serde_json::from_str(data) {
                Ok(c) => c,
                Err(_) => continue, // skip partials / keep-alives
            };

            if let Some(choice) = chunk.choices.first() {
                if let Some(text) = &choice.delta.content {
                    print!("{text}");
                    std::io::stdout().flush().ok();
                    full.push_str(text);
                }
            }
        }
    }

    Ok(full)
}