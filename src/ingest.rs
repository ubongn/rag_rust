use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

/// Extensions we accept. Everything else (images, binaries, code) is skipped.
const ALLOWED: [&str; 2] = ["md", "txt"];

/// Walk `root` recursively, return every .md/.txt file, sorted for a stable order.
pub fn collect_files(root: &Path) -> Result<Vec<PathBuf>> {
    anyhow::ensure!(root.is_dir(), "not a folder: {}", root.display());

    let mut files = Vec::new();

    for entry in WalkDir::new(root) {
        let entry = entry.with_context(|| format!("walk failed inside {}", root.display()))?;
        let path = entry.path();

        if !path.is_file() {
            continue;
        }

        let keep = path
            .extension()
            .and_then(|ext| ext.to_str()) // OsStr -> &str (fails on weird names)
            .map(|ext| ALLOWED.contains(&ext.to_ascii_lowercase().as_str()))
            .unwrap_or(false);

        if keep {
            files.push(path.to_path_buf());
        }
    }

    files.sort();
    Ok(files)
}

/// Read one file -> (file name, chunks) using the v0.1 chunker.
pub fn load_document(path: &Path) -> Result<(String, Vec<String>)> {
    let text =
        fs::read_to_string(path).with_context(|| format!("could not read {}", path.display()))?;

    // let source = path
    //     .file_name()
    //     .and_then(|n| n.to_str())
    //     .unwrap_or("unknown")
    //     .to_string();
    // canonical absolute path = stable identity, so re-indexing from any
    // folder or any spelling of the same path still dedupes correctly
    let canonical =
        fs::canonicalize(path).with_context(|| format!("could not resolve {}", path.display()))?;
    let full = canonical.display().to_string();
    // Windows quirk: canonicalize prefixes \\?\ — trim it for readable output
    let source = full.strip_prefix("\\\\?\\").unwrap_or(&full).to_string();

    // let chunks = crate::chunker::chunk(&text); // <- ADAPT: your chunker's real name/signature
    let chunks = crate::chunker::chunk(&text, 800, 100);

    Ok((source, chunks))
}
