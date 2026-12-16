//! Two-tier offline and optional-PDF integration tests for `spacy-layout`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use spacy_core::tokens::serialize::{DEFAULT_DOCBIN_ATTRS, DocBin};
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_displacy::{DisplacyStyle, RenderOptions, render_doc};
use spacy_infra::error::SpacyError;
use spacy_language::blank;
use spacy_language::language::PipePosition;
use spacy_language::pipeline::FactoryMeta;
use spacy_layout::{
    DEFAULT_HEADINGS, DocLayout, LayoutAttrs, LayoutDocExt, LayoutInput, LayoutOptions,
    LayoutSpanExt, PageLayout, SpacyLayout, SpanLayout, SpanRef, TableData,
    ensure_layout_extensions, register_layout_extensions,
};
use spacy_rules::matcher::{Matcher, PhraseMatcher};
use spacy_rules::pipeline::{EntityRuler, EntityRulerOptions, Sentencizer};

// DD:DQ-259 — Verify two-tier offline integration tests and optional SPACY_LAYOUT_TEST_PDF E2E.

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spacy_layout_it_{prefix}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Multi-page DoclingDocument JSON fixture with title/section headings, paragraphs,
/// list items, BOTTOMLEFT and TOPLEFT provenance, and a table with merged cells and headers.
fn multipage_docling_json() -> &'static str {
    r##"{
  "schema_name": "DoclingDocument",
  "version": "1.2.0",
  "name": "annual_report",
  "origin": {
    "mimetype": "application/pdf",
    "binary_hash": 123456,
    "filename": "annual_report.pdf"
  },
  "furniture": {
    "self_ref": "#/furniture",
    "children": [],
    "content_layer": "furniture",
    "name": "_root_",
    "label": "unspecified"
  },
  "body": {
    "self_ref": "#/body",
    "children": [
      { "$ref": "#/texts/0" },
      { "$ref": "#/texts/1" },
      { "$ref": "#/texts/2" },
      { "$ref": "#/texts/3" },
      { "$ref": "#/tables/0" },
      { "$ref": "#/texts/4" },
      { "$ref": "#/texts/5" }
    ],
    "content_layer": "body",
    "name": "_root_",
    "label": "unspecified"
  },
  "groups": [],
  "texts": [
    {
      "self_ref": "#/texts/0",
      "parent": { "$ref": "#/body" },
      "children": [],
      "content_layer": "body",
      "label": "title",
      "prov": [
        {
          "page_no": 1,
          "bbox": { "l": 72.0, "t": 740.0, "r": 540.0, "b": 700.0, "coord_origin": "BOTTOMLEFT" },
          "charspan": [0, 18]
        }
      ],
      "orig": "Annual Report 2026",
      "text": "Annual Report 2026"
    },
    {
      "self_ref": "#/texts/1",
      "parent": { "$ref": "#/body" },
      "children": [],
      "content_layer": "body",
      "label": "text",
      "prov": [
        {
          "page_no": 1,
          "bbox": { "l": 72.0, "t": 680.0, "r": 540.0, "b": 640.0, "coord_origin": "BOTTOMLEFT" },
          "charspan": [0, 39]
        }
      ],
      "orig": "Acme Corp expanded across Berlin today.",
      "text": "Acme Corp expanded across Berlin today."
    },
    {
      "self_ref": "#/texts/2",
      "parent": { "$ref": "#/body" },
      "children": [],
      "content_layer": "body",
      "label": "section_header",
      "level": 2,
      "prov": [
        {
          "page_no": 1,
          "bbox": { "l": 72.0, "t": 610.0, "r": 300.0, "b": 590.0, "coord_origin": "BOTTOMLEFT" },
          "charspan": [0, 17]
        }
      ],
      "orig": "Financial Summary",
      "text": "Financial Summary"
    },
    {
      "self_ref": "#/texts/3",
      "parent": { "$ref": "#/body" },
      "children": [],
      "content_layer": "body",
      "label": "list_item",
      "enumerated": false,
      "marker": "-",
      "prov": [
        {
          "page_no": 1,
          "bbox": { "l": 90.0, "t": 570.0, "r": 450.0, "b": 550.0, "coord_origin": "BOTTOMLEFT" },
          "charspan": [0, 24]
        }
      ],
      "orig": "Revenue grew steadily.",
      "text": "Revenue grew steadily."
    },
    {
      "self_ref": "#/texts/4",
      "parent": { "$ref": "#/body" },
      "children": [],
      "content_layer": "body",
      "label": "section_header",
      "level": 2,
      "prov": [
        {
          "page_no": 2,
          "bbox": { "l": 50.0, "t": 60.0, "r": 250.0, "b": 85.0, "coord_origin": "TOPLEFT" },
          "charspan": [0, 7]
        }
      ],
      "orig": "Outlook",
      "text": "Outlook"
    },
    {
      "self_ref": "#/texts/5",
      "parent": { "$ref": "#/body" },
      "children": [],
      "content_layer": "body",
      "label": "text",
      "prov": [
        {
          "page_no": 2,
          "bbox": { "l": 50.0, "t": 110.0, "r": 500.0, "b": 150.0, "coord_origin": "TOPLEFT" },
          "charspan": [0, 31]
        }
      ],
      "orig": "Hiring continues in Munich now.",
      "text": "Hiring continues in Munich now."
    }
  ],
  "pictures": [],
  "tables": [
    {
      "self_ref": "#/tables/0",
      "parent": { "$ref": "#/body" },
      "children": [],
      "content_layer": "body",
      "label": "table",
      "prov": [
        {
          "page_no": 1,
          "bbox": { "l": 72.0, "t": 520.0, "r": 540.0, "b": 420.0, "coord_origin": "BOTTOMLEFT" },
          "charspan": [0, 0]
        }
      ],
      "data": {
        "num_rows": 3,
        "num_cols": 3,
        "table_cells": [
          {
            "text": "Region",
            "row_span": 1,
            "col_span": 1,
            "start_row_offset_idx": 0,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": 0,
            "end_col_offset_idx": 1,
            "column_header": true,
            "row_header": false
          },
          {
            "text": "Totals",
            "row_span": 1,
            "col_span": 2,
            "start_row_offset_idx": 0,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": 1,
            "end_col_offset_idx": 3,
            "column_header": true,
            "row_header": false
          },
          {
            "text": "EMEA",
            "row_span": 1,
            "col_span": 1,
            "start_row_offset_idx": 1,
            "end_row_offset_idx": 2,
            "start_col_offset_idx": 0,
            "end_col_offset_idx": 1,
            "column_header": false,
            "row_header": true
          },
          {
            "text": "100",
            "row_span": 1,
            "col_span": 1,
            "start_row_offset_idx": 1,
            "end_row_offset_idx": 2,
            "start_col_offset_idx": 1,
            "end_col_offset_idx": 2,
            "column_header": false,
            "row_header": false
          },
          {
            "text": "120",
            "row_span": 1,
            "col_span": 1,
            "start_row_offset_idx": 1,
            "end_row_offset_idx": 2,
            "start_col_offset_idx": 2,
            "end_col_offset_idx": 3,
            "column_header": false,
            "row_header": false
          },
          {
            "text": "APAC",
            "row_span": 1,
            "col_span": 1,
            "start_row_offset_idx": 2,
            "end_row_offset_idx": 3,
            "start_col_offset_idx": 0,
            "end_col_offset_idx": 1,
            "column_header": false,
            "row_header": true
          },
          {
            "text": "80",
            "row_span": 1,
            "col_span": 1,
            "start_row_offset_idx": 2,
            "end_row_offset_idx": 3,
            "start_col_offset_idx": 1,
            "end_col_offset_idx": 2,
            "column_header": false,
            "row_header": false
          },
          {
            "text": "95",
            "row_span": 1,
            "col_span": 1,
            "start_row_offset_idx": 2,
            "end_row_offset_idx": 3,
            "start_col_offset_idx": 2,
            "end_col_offset_idx": 3,
            "column_header": false,
            "row_header": false
          }
        ],
        "grid": [
          [
            { "text": "Region", "row_span": 1, "col_span": 1, "start_row_offset_idx": 0, "end_row_offset_idx": 1, "start_col_offset_idx": 0, "end_col_offset_idx": 1, "column_header": true, "row_header": false },
            { "text": "Totals", "row_span": 1, "col_span": 2, "start_row_offset_idx": 0, "end_row_offset_idx": 1, "start_col_offset_idx": 1, "end_col_offset_idx": 3, "column_header": true, "row_header": false },
            { "text": "Totals", "row_span": 1, "col_span": 2, "start_row_offset_idx": 0, "end_row_offset_idx": 1, "start_col_offset_idx": 1, "end_col_offset_idx": 3, "column_header": true, "row_header": false }
          ],
          [
            { "text": "EMEA", "row_span": 1, "col_span": 1, "start_row_offset_idx": 1, "end_row_offset_idx": 2, "start_col_offset_idx": 0, "end_col_offset_idx": 1, "column_header": false, "row_header": true },
            { "text": "100", "row_span": 1, "col_span": 1, "start_row_offset_idx": 1, "end_row_offset_idx": 2, "start_col_offset_idx": 1, "end_col_offset_idx": 2, "column_header": false, "row_header": false },
            { "text": "120", "row_span": 1, "col_span": 1, "start_row_offset_idx": 1, "end_row_offset_idx": 2, "start_col_offset_idx": 2, "end_col_offset_idx": 3, "column_header": false, "row_header": false }
          ],
          [
            { "text": "APAC", "row_span": 1, "col_span": 1, "start_row_offset_idx": 2, "end_row_offset_idx": 3, "start_col_offset_idx": 0, "end_col_offset_idx": 1, "column_header": false, "row_header": true },
            { "text": "80", "row_span": 1, "col_span": 1, "start_row_offset_idx": 2, "end_row_offset_idx": 3, "start_col_offset_idx": 1, "end_col_offset_idx": 2, "column_header": false, "row_header": false },
            { "text": "95", "row_span": 1, "col_span": 1, "start_row_offset_idx": 2, "end_row_offset_idx": 3, "start_col_offset_idx": 2, "end_col_offset_idx": 3, "column_header": false, "row_header": false }
          ]
        ]
      }
    }
  ],
  "pages": {
    "1": { "page_no": 1, "size": { "width": 612.0, "height": 792.0 } },
    "2": { "page_no": 2, "size": { "width": 612.0, "height": 792.0 } }
  }
}"##
}

#[test]
fn tier1_multipage_docling_json_coords_headings_tables_and_dynamic_typed_parity() {
    let nlp = blank("xx").unwrap();
    let layout = SpacyLayout::new().unwrap();
    let doc = layout
        .call_docling_json(&nlp, multipage_docling_json())
        .unwrap();

    // Lossless text assembly with default "\n\n" separator and "TABLE" placeholder.
    let expected_text = [
        "Annual Report 2026",
        "Acme Corp expanded across Berlin today.",
        "Financial Summary",
        "Revenue grew steadily.",
        "TABLE",
        "Outlook",
        "Hiring continues in Munich now.",
    ]
    .join("\n\n");
    assert_eq!(doc.text(), expected_text);

    // Document-level layout: 2 pages, exact dimensions, dynamic == strongly typed.
    let typed_doc_layout = doc.layout_info().unwrap().unwrap();
    let dyn_doc_layout: DocLayout = doc.ext().get_as("layout").unwrap();
    assert_eq!(typed_doc_layout, dyn_doc_layout);
    assert_eq!(
        typed_doc_layout.pages,
        vec![
            PageLayout {
                page_no: 1,
                width: 612.0,
                height: 792.0
            },
            PageLayout {
                page_no: 2,
                width: 612.0,
                height: 792.0
            },
        ]
    );

    // Markdown export stored on doc._.markdown == doc.layout_markdown().
    let typed_md = doc.layout_markdown().unwrap().unwrap();
    let dyn_md: String = doc.ext().get_as("markdown").unwrap();
    assert_eq!(typed_md, dyn_md);
    assert!(typed_md.contains("Annual Report 2026"));
    assert!(typed_md.contains("EMEA"));

    // SpanGroup blocks and exact coordinate origin conversions (BOTTOMLEFT -> top-left, TOPLEFT preserved).
    let spans = doc.layout_spans().unwrap();
    assert_eq!(spans.len(), 7);
    assert_eq!(spans[0].label_().unwrap().as_ref(), "title");
    assert_eq!(spans[1].label_().unwrap().as_ref(), "text");
    assert_eq!(spans[2].label_().unwrap().as_ref(), "section_header");
    assert_eq!(spans[3].label_().unwrap().as_ref(), "list_item");
    assert_eq!(spans[4].label_().unwrap().as_ref(), "table");
    assert_eq!(spans[5].label_().unwrap().as_ref(), "section_header");
    assert_eq!(spans[6].label_().unwrap().as_ref(), "text");

    // Page 1 title (BOTTOMLEFT l=72, t=740, r=540, b=700, H=792 -> x=72, y=52, w=468, h=40)
    let title_box = spans[0].span_layout().unwrap().unwrap();
    let dyn_title_box: SpanLayout = spans[0].ext().get_as("layout").unwrap();
    assert_eq!(title_box, dyn_title_box);
    assert_eq!(
        title_box,
        SpanLayout {
            x: 72.0,
            y: 52.0,
            width: 468.0,
            height: 40.0,
            page_no: 1,
        }
    );

    // Page 2 heading (TOPLEFT l=50, t=60, r=250, b=85 -> x=50, y=60, w=200, h=25)
    let p2_heading_box = spans[5].span_layout().unwrap().unwrap();
    assert_eq!(
        p2_heading_box,
        SpanLayout {
            x: 50.0,
            y: 60.0,
            width: 200.0,
            height: 25.0,
            page_no: 2,
        }
    );

    // Heading resolution: headings themselves yield None/Null, body/list/table point to nearest preceding heading.
    assert!(spans[0].span_heading().unwrap().is_none());
    assert_eq!(spans[0].ext().get("heading").unwrap(), ExtValue::Null);

    assert_eq!(
        spans[1].span_heading().unwrap().unwrap().text(),
        "Annual Report 2026"
    );
    let dyn_h1: SpanRef = spans[1].ext().get_as("heading").unwrap();
    assert_eq!(dyn_h1, SpanRef::new(spans[0].start(), spans[0].end()));

    assert!(spans[2].span_heading().unwrap().is_none());
    assert_eq!(
        spans[3].span_heading().unwrap().unwrap().text(),
        "Financial Summary"
    );
    assert_eq!(
        spans[4].span_heading().unwrap().unwrap().text(),
        "Financial Summary"
    );
    assert!(spans[5].span_heading().unwrap().is_none());
    assert_eq!(spans[6].span_heading().unwrap().unwrap().text(), "Outlook");

    // Computed doc._.pages == doc.layout_pages(): 5 spans on page 1, 2 spans on page 2.
    let typed_pages = doc.layout_pages().unwrap();
    let dyn_pages: Vec<(PageLayout, Vec<SpanRef>)> = doc.ext().get_as("pages").unwrap();
    assert_eq!(typed_pages.len(), 2);
    assert_eq!(dyn_pages.len(), 2);
    assert_eq!(typed_pages[0].1.len(), 5);
    assert_eq!(typed_pages[1].1.len(), 2);
    for ((tp, tspans), (dp, drefs)) in typed_pages.iter().zip(dyn_pages.iter()) {
        assert_eq!(tp, dp);
        let typed_refs: Vec<SpanRef> = tspans
            .iter()
            .map(|s| SpanRef::new(s.start(), s.end()))
            .collect();
        assert_eq!(typed_refs, *drefs);
    }

    // Computed doc._.tables == doc.layout_tables(), merged col_span=2 and header flags restored.
    let typed_tables = doc.layout_tables().unwrap();
    let dyn_tables: Vec<SpanRef> = doc.ext().get_as("tables").unwrap();
    assert_eq!(typed_tables.len(), 1);
    assert_eq!(
        dyn_tables,
        vec![SpanRef::new(typed_tables[0].start(), typed_tables[0].end())]
    );
    let table = typed_tables[0].span_table().unwrap().unwrap();
    let dyn_table: TableData = typed_tables[0].ext().get_as("data").unwrap();
    assert_eq!(table, dyn_table);
    assert_eq!(table.shape(), (2, 3));
    assert_eq!(table.columns, vec!["Region", "Totals", "Totals"]);
    assert_eq!(table.cell(0, 0), Some("EMEA"));
    assert_eq!(table.cell(1, 2), Some("95"));
    assert_eq!(table.column(0), Some(vec!["EMEA", "APAC"]));
    assert!(
        table
            .cells
            .iter()
            .any(|c| c.text == "Totals" && c.col_span == 2 && c.is_column_header)
    );
    assert!(
        table
            .cells
            .iter()
            .any(|c| c.text == "EMEA" && c.is_row_header)
    );
    assert!(table.to_markdown().contains("| Region | Totals | Totals |"));
    assert!(table.to_csv().contains("EMEA,100,120"));
}

#[test]
fn tier1_markdown_html_bytes_path_custom_attrs_and_display_table() {
    let nlp = blank("xx").unwrap();
    let layout = SpacyLayout::new().unwrap();

    // Markdown input: no page metadata -> layout_pages() is empty, spans & tables work.
    let md =
        "# Guide\n\nIntro paragraph.\n\n## Data\n\n| Key | Val |\n| --- | --- |\n| alpha | 1 |\n";
    let md_doc = layout.call(&nlp, LayoutInput::Markdown(md)).unwrap();
    assert!(md_doc.layout_pages().unwrap().is_empty());
    let dyn_md_pages: Vec<(PageLayout, Vec<SpanRef>)> = md_doc.ext().get_as("pages").unwrap();
    assert!(dyn_md_pages.is_empty());
    assert_eq!(md_doc.layout_tables().unwrap().len(), 1);
    assert_eq!(
        md_doc.layout_tables().unwrap()[0]
            .span_heading()
            .unwrap()
            .unwrap()
            .text(),
        "Data"
    );

    // HTML input via both LayoutInput::Html and LayoutInput::Bytes.
    let html = "<html><body><h1>Release Notes</h1><p>Initial build.</p><table><tr><th>Name</th><th>Status</th></tr><tr><td>Core</td><td>Ready</td></tr></table></body></html>";
    let html_doc = layout.call(&nlp, LayoutInput::Html(html)).unwrap();
    let bytes_doc = layout
        .call_bytes(&nlp, html.as_bytes(), "notes.html")
        .unwrap();
    assert_eq!(html_doc.text(), bytes_doc.text());
    assert_eq!(html_doc.layout_tables().unwrap().len(), 1);
    let html_tbl = html_doc.layout_tables().unwrap()[0]
        .span_table()
        .unwrap()
        .unwrap();
    assert_eq!(html_tbl.columns, vec!["Name", "Status"]);
    assert_eq!(html_tbl.rows, vec![vec!["Core", "Ready"]]);

    // LayoutInput::Path on disk.
    let dir = unique_temp_dir("path");
    let md_path = dir.join("sample.md");
    fs::write(&md_path, md).unwrap();
    let disk_doc = layout.call_path(&nlp, &md_path).unwrap();
    assert_eq!(disk_doc.text(), md_doc.text());
    let _ = fs::remove_dir_all(&dir);

    // Custom LayoutAttrs + custom display_table callback.
    let custom_attrs = LayoutAttrs {
        doc_layout: String::from("doc_geo"),
        doc_pages: String::from("doc_pages"),
        doc_tables: String::from("doc_tables"),
        doc_markdown: String::from("doc_md"),
        span_layout: String::from("box_geo"),
        span_heading: String::from("parent_hdr"),
        span_group: String::from("blocks"),
        span_data: String::from("tbl_payload"),
    };
    let custom_opts = LayoutOptions::default()
        .with_attrs(custom_attrs.clone())
        .with_display_table(|t| format!("[Table {}x{}]", t.num_rows, t.num_cols));
    let custom_layout = SpacyLayout::with_options(custom_opts).unwrap();
    let custom_doc = custom_layout
        .call_docling_json(&nlp, multipage_docling_json())
        .unwrap();

    assert!(custom_doc.text().contains("[Table 2x3]"));
    let custom_tables = custom_doc.layout_tables_with_attrs(&custom_attrs).unwrap();
    assert_eq!(custom_tables.len(), 1);
    assert_eq!(custom_tables[0].text(), "[Table 2x3]");
    let custom_tbl_dyn: TableData = custom_tables[0].ext().get_as("tbl_payload").unwrap();
    let custom_tbl_typed = custom_tables[0]
        .span_table_with(&custom_attrs)
        .unwrap()
        .unwrap();
    assert_eq!(custom_tbl_dyn, custom_tbl_typed);
    let custom_headings: Vec<String> = DEFAULT_HEADINGS.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(
        custom_tables[0]
            .span_heading_with(&custom_attrs, &custom_headings)
            .unwrap()
            .unwrap()
            .text(),
        "Financial Summary"
    );
}

#[test]
fn tier1_docbin_roundtrip_into_fresh_vocab_preserves_all_extensions() {
    let nlp = blank("xx").unwrap();
    let layout = SpacyLayout::new().unwrap();
    let orig = layout
        .call_docling_json(&nlp, multipage_docling_json())
        .unwrap();

    let mut bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
    bin.add(&orig).unwrap();

    // Bytes round-trip into a brand-new Vocab.
    let raw = bin.to_bytes().unwrap();
    let loaded_bin = DocBin::from_bytes(&raw).unwrap();
    let fresh_vocab = Arc::new(Vocab::new());
    let headings: Vec<String> = DEFAULT_HEADINGS.iter().map(|s| (*s).to_string()).collect();
    ensure_layout_extensions(&fresh_vocab, &LayoutAttrs::default(), &headings).unwrap();

    let docs = loaded_bin.get_docs(Arc::clone(&fresh_vocab)).unwrap();
    assert_eq!(docs.len(), 1);
    let restored = &docs[0];

    assert_eq!(restored.text(), orig.text());
    assert_eq!(restored.layout_info().unwrap(), orig.layout_info().unwrap());
    assert_eq!(
        restored.layout_markdown().unwrap(),
        orig.layout_markdown().unwrap()
    );
    assert_eq!(
        restored.ext().get("pages").unwrap(),
        orig.ext().get("pages").unwrap()
    );
    assert_eq!(
        restored.ext().get("tables").unwrap(),
        orig.ext().get("tables").unwrap()
    );

    let orig_spans = orig.layout_spans().unwrap();
    let rest_spans = restored.layout_spans().unwrap();
    assert_eq!(rest_spans.len(), orig_spans.len());
    for (o, r) in orig_spans.iter().zip(rest_spans.iter()) {
        assert_eq!(r.span_layout().unwrap(), o.span_layout().unwrap());
        assert_eq!(r.span_table().unwrap(), o.span_table().unwrap());
        assert_eq!(
            r.span_heading().unwrap().map(|s| s.text().to_string()),
            o.span_heading().unwrap().map(|s| s.text().to_string())
        );
    }

    // Disk round-trip into another fresh Vocab.
    let dir = unique_temp_dir("docbin");
    let path = dir.join("layout.spacy");
    bin.to_disk(&path).unwrap();
    let from_disk = DocBin::from_disk(&path).unwrap();
    let disk_vocab = Arc::new(Vocab::new());
    ensure_layout_extensions(&disk_vocab, &LayoutAttrs::default(), &headings).unwrap();
    let disk_docs = from_disk.get_docs(Arc::clone(&disk_vocab)).unwrap();
    assert_eq!(disk_docs[0].layout_tables().unwrap().len(), 1);
    assert_eq!(
        disk_docs[0].layout_tables().unwrap()[0]
            .span_table()
            .unwrap(),
        orig.layout_tables().unwrap()[0].span_table().unwrap()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tier1_downstream_core_pipeline_matchers_rulers_and_displacy() {
    let mut nlp = blank("xx").unwrap();
    nlp.add_pipe_instance(
        "sentencizer",
        Box::new(Sentencizer::new("sentencizer")),
        FactoryMeta::new("sentencizer"),
        PipePosition::Last,
    )
    .unwrap();

    let mut ruler = EntityRuler::with_options(
        Arc::clone(nlp.vocab()),
        "entity_ruler",
        EntityRulerOptions::new(),
    )
    .unwrap();
    ruler
        .add_patterns_from_json(
            r#"[
                {"label": "ORG", "pattern": "Acme Corp"},
                {"label": "GPE", "pattern": "Berlin"},
                {"label": "GPE", "pattern": "Munich"}
            ]"#,
        )
        .unwrap();
    nlp.add_pipe_instance(
        "entity_ruler",
        Box::new(ruler),
        FactoryMeta::new("entity_ruler"),
        PipePosition::Last,
    )
    .unwrap();

    let layout = SpacyLayout::new().unwrap();
    let doc = layout
        .call_docling_json(&nlp, multipage_docling_json())
        .unwrap();

    // Run downstream core pipeline over the layout Doc.
    let doc = nlp.process_doc(doc).unwrap();
    assert!(doc.is_sentenced());
    assert!(!doc.sents().unwrap().is_empty());

    let ents: Vec<(String, String)> = doc
        .ents()
        .iter()
        .map(|e| {
            (
                e.text().to_string(),
                e.label_().unwrap().as_ref().to_string(),
            )
        })
        .collect();
    assert_eq!(
        ents,
        vec![
            (String::from("Acme Corp"), String::from("ORG")),
            (String::from("Berlin"), String::from("GPE")),
            (String::from("Munich"), String::from("GPE")),
        ]
    );

    // Token Matcher and PhraseMatcher run cleanly on the layout Doc.
    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add_from_json("REV", &[r#"[{"LOWER": "revenue"}]"#], None, None)
        .unwrap();
    let token_matches = matcher.call(&doc).unwrap();
    assert_eq!(token_matches.len(), 1);

    let mut phrase_matcher = PhraseMatcher::new(Arc::clone(nlp.vocab()));
    let phrase_doc = nlp.make_doc("Financial Summary").unwrap();
    phrase_matcher.add("FIN", &[&phrase_doc]).unwrap();
    let phrase_matches = phrase_matcher.call(&doc).unwrap();
    assert_eq!(phrase_matches.len(), 1);

    // spacy-displacy renders both entities and the "layout" SpanGroup cleanly.
    let ent_html = render_doc(&doc, DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
    assert!(ent_html.contains("Acme Corp"));
    assert!(ent_html.contains("Berlin"));

    let span_opts = RenderOptions {
        spans_key: String::from("layout"),
        ..RenderOptions::default()
    };
    let span_html = render_doc(&doc, DisplacyStyle::Span, &span_opts).unwrap();
    assert!(span_html.contains("Annual"));
    assert!(span_html.contains("Report"));
    assert!(span_html.contains("2026"));
    assert!(span_html.contains("title"));

    // DD:DQ-352 — Downstream Language to_disk / load_from_disk roundtrip preserves SpacyLayout linkage (DQ-258 non-Pipe boundary).
    let saved_lang_dir = unique_temp_dir("downstream_lang_disk");
    nlp.to_disk(&saved_lang_dir, &[]).unwrap();
    let lang_reg = spacy_rules::builtin_language_registry().unwrap();
    let factory_reg = spacy_rules::builtin_factory_registry().unwrap();
    let reloaded_nlp = spacy_language::language::Language::load_from_disk(
        &saved_lang_dir,
        spacy_language::language::FromConfigOptions {
            lang_registry: Some(&lang_reg),
            factory_registry: Some(&factory_reg),
            ..spacy_language::language::FromConfigOptions::default()
        },
    )
    .unwrap();
    let doc_reloaded = layout
        .call_docling_json(&reloaded_nlp, multipage_docling_json())
        .unwrap();
    let doc_reloaded = reloaded_nlp.process_doc(doc_reloaded).unwrap();
    assert_eq!(doc_reloaded.text(), doc.text());
    assert_eq!(doc_reloaded.ents().len(), doc.ents().len());
    assert_eq!(
        doc_reloaded.layout_info().unwrap(),
        doc.layout_info().unwrap()
    );
    assert_eq!(
        doc_reloaded.layout_tables().unwrap().len(),
        doc.layout_tables().unwrap().len()
    );
    let _ = std::fs::remove_dir_all(&saved_lang_dir);
}

#[test]
fn tier1_multithreaded_determinism_and_pipe_streaming() {
    let nlp = Arc::new(blank("xx").unwrap());
    let layout = Arc::new(SpacyLayout::new().unwrap());
    let json = multipage_docling_json();

    let baseline = Arc::new(layout.call_docling_json(&nlp, json).unwrap());

    // Multi-threaded Arc<SpacyLayout> + Arc<Language> determinism.
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let nlp_ref = Arc::clone(&nlp);
            let layout_ref = Arc::clone(&layout);
            let baseline_ref = Arc::clone(&baseline);
            handles.push(scope.spawn(move || {
                let d = layout_ref.call_docling_json(&nlp_ref, json).unwrap();
                assert_eq!(d.text(), baseline_ref.text());
                assert_eq!(
                    d.layout_info().unwrap(),
                    baseline_ref.layout_info().unwrap()
                );
                assert_eq!(d.layout_tables().unwrap().len(), 1);
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    });

    // Lazy pipe preserves input order and propagates per-item errors without skipping.
    let inputs = vec![
        LayoutInput::Markdown("# First\n\nAlpha."),
        LayoutInput::DoclingJson("{invalid"),
        LayoutInput::Html("<h1>Third</h1><p>Gamma.</p>"),
    ];
    let results: Vec<_> = layout.pipe(&nlp, inputs).collect();
    assert_eq!(results.len(), 3);
    assert!(results[0].as_ref().unwrap().text().contains("Alpha."));
    assert!(matches!(results[1], Err(SpacyError::Serialization { .. })));
    assert!(results[2].as_ref().unwrap().text().contains("Gamma."));

    // pipe_tuples preserves context pairing and order.
    let pairs = vec![
        (LayoutInput::Markdown("# A\n\nOne."), 10usize),
        (LayoutInput::Markdown("# B\n\nTwo."), 20usize),
    ];
    let out: Vec<(String, usize)> = layout
        .pipe_tuples(&nlp, pairs)
        .map(|res| {
            let (doc, id) = res.unwrap();
            (doc.text().to_string(), id)
        })
        .collect();
    assert_eq!(out[0].1, 10);
    assert!(out[0].0.contains("One."));
    assert_eq!(out[1].1, 20);
    assert!(out[1].0.contains("Two."));
}

#[test]
fn tier1_strict_error_paths_and_e088_guard() {
    let mut nlp = blank("xx").unwrap();
    let layout = SpacyLayout::new().unwrap();

    // Missing file -> SpacyError::Io
    let missing = layout.call_path(&nlp, "/nonexistent/path/does_not_exist.md");
    assert!(matches!(missing, Err(SpacyError::Io(_))));

    // Empty filename, missing extension, unsupported extension -> InvalidInput
    assert!(matches!(
        layout.call_bytes(&nlp, b"hello", ""),
        Err(SpacyError::InvalidInput(_))
    ));
    assert!(matches!(
        layout.call_bytes(&nlp, b"hello", "no_extension"),
        Err(SpacyError::InvalidInput(_))
    ));
    assert!(matches!(
        layout.call_bytes(&nlp, b"hello", "archive.unsupportedext"),
        Err(SpacyError::InvalidInput(_))
    ));

    // PDF / image inputs without `pdf` feature -> InvalidInput
    #[cfg(not(feature = "pdf"))]
    {
        assert!(matches!(
            layout.call_bytes(&nlp, b"%PDF-1.4", "report.pdf"),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            layout.call_bytes(&nlp, b"\x89PNG\r\n\x1a\n", "scan.png"),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    // Corrupted JSON and valid non-Docling JSON -> Serialization (no silent Code-block fallback)
    assert!(matches!(
        layout.call_docling_json(&nlp, "{not valid json"),
        Err(SpacyError::Serialization { .. })
    ));
    assert!(matches!(
        layout.call_docling_json(&nlp, r#"{"hello": "world"}"#),
        Err(SpacyError::Serialization { .. })
    ));
    assert!(matches!(
        layout.call_bytes(&nlp, br#"{"generic": true}"#, "plain.json"),
        Err(SpacyError::Serialization { .. })
    ));

    // Empty LayoutAttrs rejected at construction time
    let bad_attrs = LayoutAttrs {
        doc_layout: String::from("   "),
        ..LayoutAttrs::default()
    };
    assert!(matches!(
        SpacyLayout::with_options(LayoutOptions::default().with_attrs(bad_attrs)),
        Err(SpacyError::InvalidInput(_))
    ));

    // Duplicate registration with force = false -> E090
    let fresh_vocab = Vocab::new();
    let headings: Vec<String> = DEFAULT_HEADINGS.iter().map(|s| (*s).to_string()).collect();
    register_layout_extensions(&fresh_vocab, &LayoutAttrs::default(), &headings, false).unwrap();
    let dup_err =
        register_layout_extensions(&fresh_vocab, &LayoutAttrs::default(), &headings, false)
            .unwrap_err();
    assert_eq!(dup_err.code(), Some("E090"));

    // Writing to read-only computed properties -> E119
    let mut doc = layout
        .call_docling_json(&nlp, multipage_docling_json())
        .unwrap();
    assert_eq!(
        doc.ext_mut()
            .set("pages", ExtValue::Null)
            .unwrap_err()
            .code(),
        Some("E119")
    );
    assert_eq!(
        doc.ext_mut()
            .set("tables", ExtValue::Null)
            .unwrap_err()
            .code(),
        Some("E119")
    );
    assert_eq!(
        doc.span_ext_mut(0, 1)
            .unwrap()
            .set("heading", ExtValue::Null)
            .unwrap_err()
            .code(),
        Some("E119")
    );

    // Empty DoclingDocument (zero body children) -> 0-token empty Doc
    let empty_json = r##"{"schema_name":"DoclingDocument","name":"empty","body":{"self_ref":"#/body","children":[],"name":"_root_","label":"unspecified"},"texts":[],"tables":[],"pictures":[],"groups":[],"pages":{}}"##;
    let empty_doc = layout.call_docling_json(&nlp, empty_json).unwrap();
    assert!(empty_doc.is_empty());
    assert!(empty_doc.layout_spans().unwrap().is_empty());

    // Language::max_length guard (E088) propagated through SpacyLayout::call
    nlp.set_max_length(5);
    let too_long = layout.call(
        &nlp,
        LayoutInput::Markdown("# Heading\n\nMore than five chars."),
    );
    assert_eq!(too_long.unwrap_err().code(), Some("E088"));
}

// DD:DQ-353 — Require explicit --features pdf and SPACY_LAYOUT_TEST_PDF without silent pass when ignored test runs.
#[test]
#[ignore = "requires SPACY_LAYOUT_TEST_PDF environment variable and --features pdf"]
fn tier2_real_pdf_conversion_and_downstream_pipeline() {
    #[cfg(not(feature = "pdf"))]
    {
        panic!(
            "tier2_real_pdf_conversion_and_downstream_pipeline requires `--features pdf` and \
             SPACY_LAYOUT_TEST_PDF=/path/to/document.pdf; run: \
             SPACY_LAYOUT_TEST_PDF=/path/to/document.pdf cargo test -p spacy-resf-layout --features pdf \
             --test integration tier2_real_pdf_conversion_and_downstream_pipeline -- --ignored --nocapture"
        );
    }
    #[cfg(feature = "pdf")]
    {
        let pdf_path = std::env::var("SPACY_LAYOUT_TEST_PDF").expect(
            "set SPACY_LAYOUT_TEST_PDF=/path/to/document.pdf to run \
             tier2_real_pdf_conversion_and_downstream_pipeline",
        );
        let mut nlp = blank("xx").unwrap();
        nlp.add_pipe_instance(
            "sentencizer",
            Box::new(Sentencizer::new("sentencizer")),
            FactoryMeta::new("sentencizer"),
            PipePosition::Last,
        )
        .unwrap();
        let layout = SpacyLayout::new().unwrap();
        let doc = layout.call_path(&nlp, &pdf_path).unwrap();
        assert!(!doc.is_empty());
        assert!(!doc.layout_spans().unwrap().is_empty());
        assert!(!doc.layout_pages().unwrap().is_empty());
        let doc = nlp.process_doc(doc).unwrap();
        assert!(doc.is_sentenced());
    }
}
