# spacy-resf-layout

Independent MIT-licensed document layout preprocessing satellite crate for [`spacy-resf`](https://github.com/luxiant/spacy). Converts structured documents through an isolated `docling` adapter and populates `spacy::Doc` instances with layout span groups, page and bounding-box metadata, heading references, Markdown exports, and structured table data.

## Usage

```toml
[dependencies]
spacy-resf-layout = "1.0"
```

```rust
use spacy_language::blank;
use spacy_layout::{LayoutDocExt, LayoutInput, LayoutSpanExt, SpacyLayout};

fn main() -> spacy_infra::error::Result<()> {
    let nlp = blank("xx")?;
    let layout = SpacyLayout::new()?;
    let doc = layout.call(
        &nlp,
        LayoutInput::Markdown("# Quarterly Report\n\nRevenue increased.\n\n| Metric | Value |\n| --- | --- |\n| Q1 | 42 |\n"),
    )?;

    for span in doc.layout_spans()? {
        let heading = span.span_heading()?;
        if let Some(table) = span.span_table()? {
            println!("Table under {:?}:\n{}", heading.map(|h| h.text()), table.to_markdown());
        }
    }
    Ok(())
}
```

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Yes | Declarative and pre-converted formats only (Markdown, HTML, Docling JSON, DOCX, PPTX, XLSX, CSV, AsciiDoc, LaTeX, EPUB, RTF) with no ONNX Runtime downloads |
| `pdf` | No | Enables `docling/pdf` for PDF and raster image conversion via `docling-pdf`, `docling-onnx`, and `ort` |

```bash
cargo add spacy-resf-layout --features pdf
```

## License and Attribution

- This crate (`spacy-resf-layout`) is licensed under the **MIT License**. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE).
- API design and extension conventions derive from [`explosion/spacy-layout`](https://github.com/explosion/spacy-layout) (MIT License).
- Document parsing and layout conversion delegate internally to [`docling`](https://github.com/docling-project/docling.rs) `2.100.1` (`docling` and `docling-core`, MIT License). Neither the `docling` nor `docling-core` `crates.io` archive bundles a standalone `LICENSE` or `NOTICE` file; licensing is declared via `Cargo.toml` metadata.
- Enabling the optional `pdf` feature activates `docling/pdf`, which pulls in `docling-pdf` (`MIT AND BSD-3-Clause`), `docling-onnx` (`MIT`), and `ort` (`download-binaries` enabled by upstream, which downloads native ONNX Runtime libraries at build time unless overridden by `ort` environment configuration).
