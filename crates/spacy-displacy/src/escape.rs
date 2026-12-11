//! Strict HTML/SVG XSS escaping, URL scheme sanitization, and template minification (`DQ-217`).

// DD:DQ-217 — Apply strict 5-character HTML/SVG XSS escaping and dangerous KB URL scheme blocking.

/// Escape the five HTML/SVG special characters (`&`, `<`, `>`, `"`, `'`) to prevent XSS injection.
#[must_use]
pub fn escape_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            other => out.push(other),
        }
    }
    out
}

/// Sanitize a KB link URL by rejecting dangerous executable schemes (`javascript:`, `data:`,
/// `vbscript:`) regardless of leading whitespace, control characters, or ASCII casing, and
/// HTML-escaping the resulting attribute value.
///
/// Dangerous URLs are replaced with `"#"`.
#[must_use]
pub fn sanitize_kb_url(url: &str) -> String {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return String::from("#");
    }
    // Strip ASCII control characters and whitespace before scheme inspection to defeat
    // browser URL-parser scheme smuggling such as `java\tscript:` or ` \x01javascript:`.
    let normalized: String = trimmed
        .chars()
        .filter(|c| !c.is_control() && !c.is_whitespace())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if normalized.starts_with("javascript:")
        || normalized.starts_with("data:")
        || normalized.starts_with("vbscript:")
    {
        return String::from("#");
    }
    escape_html(trimmed)
}

/// Perform spaCy-compatible rudimentary HTML minification (trims outer whitespace, strips
/// 4-space indentation blocks and newline characters).
#[must_use]
pub fn minify_html(html: &str) -> String {
    html.trim().replace("    ", "").replace('\n', "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_html_encodes_all_five_special_chars() {
        assert_eq!(
            escape_html("<script>alert(\"x\" & 'y')</script>"),
            "&lt;script&gt;alert(&quot;x&quot; &amp; &#x27;y&#x27;)&lt;/script&gt;"
        );
    }

    #[test]
    fn sanitize_kb_url_blocks_dangerous_schemes_and_preserves_safe_urls() {
        assert_eq!(sanitize_kb_url("javascript:alert(1)"), "#");
        assert_eq!(sanitize_kb_url("  JaVaScRiPt:alert(1)"), "#");
        assert_eq!(sanitize_kb_url("java\tscript:alert(1)"), "#");
        assert_eq!(sanitize_kb_url("DATA:text/html,<script>x</script>"), "#");
        assert_eq!(sanitize_kb_url("vbscript:msgbox(1)"), "#");
        assert_eq!(sanitize_kb_url(""), "#");
        assert_eq!(
            sanitize_kb_url("https://www.wikidata.org/wiki/Q42?a=1&b=\"2\""),
            "https://www.wikidata.org/wiki/Q42?a=1&amp;b=&quot;2&quot;"
        );
    }

    #[test]
    fn minify_html_matches_upstream_semantics() {
        let input = "\n<div>\n    <span>hi</span>\n</div>\n";
        assert_eq!(minify_html(input), "<div><span>hi</span></div>");
    }
}
