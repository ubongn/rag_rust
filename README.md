# rag

A local RAG (Retrieval-Augmented Generation) pipeline in Rust: index your
documents, search them by meaning, and get grounded answers from a local
LLM — 100% offline via Ollama.

## Pipeline

```
docs -> chunk -> embed -> store (index.json) -> cosine search -> grounded LLM answer
```

## Prerequisites

- Rust (any recent stable) and [Ollama](https://ollama.com)
- Models: `ollama pull nomic-embed-text` and `ollama pull llama3.2:3b`

## Usage

```bash
cargo run -- index ./docs        # index every .md/.txt in a folder (or a single file)
cargo run -- index ./docs        # re-running refreshes instead of duplicating
cargo run -- search "chunk overlap" -t 5
cargo run -- ask "how long do I boil the pasta?"
cargo run -- ask "what is quantum computing?"   # grounded refusal: "I don't know"
cargo test                       # 9 unit tests (cosine math, chunker, sources)
```

## Modules

| File | Role |
|---|---|
| `chunker.rs` | Splits text into overlapping chunks (char-boundary safe) |
| `embed.rs`   | Embeddings client (Ollama `/v1/embeddings`, OpenAI-compatible) |
| `store.rs`   | `VectorStore` — JSON persistence + brute-force cosine search |
| `ingest.rs`  | `walkdir` folder walking, .md/.txt filtering, file loading |
| `answer.rs`  | Grounded prompt builder + SSE streaming chat client |
| `main.rs`    | clap subcommands: `index` / `search` / `ask` |

## Notes

- Answers are grounded: the system prompt forbids the model from using
  anything but the retrieved context, and citations point at source files.
- Index persistence is plain JSON via serde — one struct with
  `#[derive(Serialize, Deserialize)]`.
- Re-indexing a folder drops that folder's old chunks (`Vec::retain`) and
  appends fresh ones; other files' entries are preserved.
