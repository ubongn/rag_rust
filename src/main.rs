mod answer;
mod chunker;
mod embed;
mod ingest;
mod store;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use std::collections::BTreeMap;
use std::io::Write;
use store::VectorStore;

const INDEX_PATH: &str = "index.json";

#[derive(Parser)]
#[command(name = "rag", about = "Local RAG pipeline")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Index a file or a folder of .md/.txt files (re-indexing a folder refreshes it)
    Index {
        path: String,
    },

    /// Semantic search over everything indexed so far
    Search {
        query: String,
        /// Number of results
        #[arg(short, long, default_value_t = 5)]
        top: usize,
    },

    /// Answer a question using your indexed documents (RAG)
    Ask {
        question: String,
        /// How many chunks to feed the model
        #[arg(short, long, default_value_t = 3)]
        top: usize,
    },
    List,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Index { path } => {
            // accept a single file OR a whole folder
            let root = std::path::Path::new(&path);
            let files = if root.is_file() {
                // single file: collect_files never sees it, so check the extension here
                let ext = root.extension().and_then(|e| e.to_str()).unwrap_or("");
                ensure!(
                    ext == "md" || ext == "txt",
                    "not a .md or .txt file: {path}"
                );
                vec![root.to_path_buf()]
            } else {
                ingest::collect_files(root)?
            };
            if files.is_empty() {
                anyhow::bail!("no .md or .txt files found in {path}");
            }

            // read + chunk every file, remembering the source
            let mut sources: Vec<String> = Vec::new();
            let mut chunks: Vec<String> = Vec::new();
            for file in &files {
                let (source, texts) = ingest::load_document(file)?;
                println!("chunking {source}: {} chunks", texts.len());
                for text in texts {
                    sources.push(source.clone());
                    chunks.push(text);
                }
            }
            ensure!(!chunks.is_empty(), "no indexable text found in {path}");

            let vectors = embed::embed(&chunks).await?;
            println!(
                "embedded {} vectors, dim = {}",
                vectors.len(),
                vectors[0].len()
            );

            let mut store = VectorStore::load(INDEX_PATH).unwrap_or_default();

            // drop stale copies of these files, then append fresh ones —
            // re-indexing a folder refreshes it instead of duplicating it
            store.entries.retain(|e| !sources.contains(&e.source));

            for ((source, text), vector) in sources.into_iter().zip(chunks).zip(vectors) {
                store.add(text, source, vector);
            }
            store.save(INDEX_PATH)?;

            println!(
                "index saved to {INDEX_PATH} ({} total entries)",
                store.entries.len()
            );
        }

        Commands::Search { query, top } => {
            let store = VectorStore::load(INDEX_PATH).with_context(|| {
                format!("failed to load {INDEX_PATH} — run `rag index <path>` first")
            })?;

            let queries = vec![query.clone()];
            let qvectors = embed::embed(&queries).await?;
            let qvector = &qvectors[0];

            println!("searching {} entries...\n", store.entries.len());
            for (rank, hit) in store.search(qvector, top).into_iter().enumerate() {
                let preview: String = hit.text.chars().take(120).collect();
                println!(
                    "#{}  score {:.4}  [{}] (chunk {})",
                    rank + 1,
                    hit.score,
                    hit.source,
                    hit.index
                );
                println!("    {preview}\n");
            }
        }

        Commands::Ask { question, top } => {
            let store = VectorStore::load(INDEX_PATH).with_context(|| {
                format!("failed to load {INDEX_PATH} — run `rag index <path>` first")
            })?;

            let queries = vec![question.clone()];
            let qvectors = embed::embed(&queries).await?;
            let hits = store.search(&qvectors[0], top);

            println!("retrieved {} chunks:\n", hits.len());
            for (rank, hit) in hits.iter().enumerate() {
                let preview: String = hit.text.chars().take(70).collect();
                println!(
                    "  [{}] {} (score {:.3}): {}...",
                    rank + 1,
                    hit.source,
                    hit.score,
                    preview
                );
            }

            let messages = answer::build_messages(&question, &hits);
            print!("\nassistant > ");
            std::io::stdout().flush().ok();

            answer::stream_answer(&messages).await?;
            println!();
        }
        // Commands::List => {
        //     let store = VectorStore::load(INDEX_PATH).with_context(|| {
        //         format!("failed to load {INDEX_PATH} — run `rag index <path>` first")
        //     })?;
        //     println!("{} entries", store.entries.len()); // scaffold — replace in step B
        // }
        Commands::List => {
            let store = VectorStore::load(INDEX_PATH).with_context(|| {
                format!("failed to load {INDEX_PATH} — run `rag index <path>` first")
            })?;

            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for e in &store.entries {
                *counts.entry(e.source.as_str()).or_insert(0) += 1;
            }

            for (src, n) in &counts {
                println!("{src:<18} {n:>3} chunks");
            }
            println!("{} sources, {} entries", counts.len(), store.entries.len());
        }
    }

    Ok(())
}
