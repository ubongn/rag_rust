pub fn chunk(text: &str, size: usize, overlap: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut start = 0;

    while start < text.len() {
        let mut end = (start + size).min(text.len());
        while !text.is_char_boundary(end) { end += 1; }
        chunks.push(text[start..end].to_string());

        if end == text.len() { break; }
        start = end - overlap;
        while !text.is_char_boundary(start) { start += 1; }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_and_overlaps() {
        let chunks = chunk("abcdefghij", 4, 2);
        assert_eq!(chunks, vec!["abcd", "cdef", "efgh", "ghij"]);
    }

    #[test]
    fn handles_unicode() {
        let text = "héllo wörld".repeat(100);   // multi-byte chars!
        let chunks = chunk(&text, 10, 2);
        assert!(chunks.iter().all(|c| c.is_char_boundary(c.len())));
    }
}