# spacy-layout

`spacy-layout` is an independent MIT-licensed satellite crate for the Rust `spacy` workspace. It converts structured documents with [`docling`](https://crates.io/crates/docling) and populates `spacy::Doc` instances with layout span groups, page and bounding-box metadata, heading links, Markdown exports, and structured table data.

## Provenance and Licensing

- API design and extension conventions derive from [`explosion/spacy-layout`](https://github.com/explosion/spacy-layout) (MIT license).
- Document parsing and layout conversion delegate internally to [`docling`](https://github.com/docling-project/docling.rs) `2.100.1` (`docling` and `docling-core`, MIT license). Neither the `docling` nor `docling-core` `crates.io` archive bundles a standalone `LICENSE` or `NOTICE` file; licensing is declared via `Cargo.toml` metadata.
- Enabling the optional `pdf` feature activates `docling/pdf`, which pulls in `docling-pdf` (`MIT AND BSD-3-Clause`), `docling-onnx` (`MIT`), and `ort` (`download-binaries` enabled by upstream, which downloads native ONNX Runtime libraries at build time unless overridden by `ort` environment configuration).

## Installation and Features

Install `spacy-layout` alongside the `spacy` core crates without modifying the root `spacy` dependency tree:

```sh
cargo add spacy-layout
```

Feature boundaries:

- `default = []`: declarative and pre-converted formats only, with no ONNX Runtime or native binary downloads. Supported inputs include Markdown (`.md`), HTML (`.html`, `.htm`), pre-converted Docling JSON (`.json`), DOCX, PPTX, XLSX, CSV, AsciiDoc, LaTeX, EPUB, RTF, and other declarative formats compiled into `docling` without `pdf`.
- `pdf`: enables `docling/pdf` for PDF and raster image conversion via the `docling-pdf` layout, TableFormer, and OCR pipeline.

```sh
cargo add spacy-layout --features pdf
```

## Usage

```rust,no_run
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
