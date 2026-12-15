//! Private opaque adapter isolating the `docling` converter and `DoclingDocument` model.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use docling::{
    ContentLayer, ContentLayers, DoclingDocument, DocumentConverter, InputFormat, Node,
    SourceDocument,
};
use serde::Deserialize;
use serde::de::{self, MapAccess, Visitor};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::json_loads;

use crate::error::map_conversion_error;
use crate::options::LayoutInput;
use crate::types::{PageLayout, SpanLayout, TableCell, TableData};

// DD:DQ-250 — Consume docling behind default-features = false with optional pdf feature boundary.
// DD:DQ-251 — Keep DocumentConverter and DoclingDocument private inside a Send + Sync opaque adapter.
// DD:DQ-256 — Enforce strict input validation for Path, Bytes, Markdown, Html, and DoclingJson.

const LOCATION_GRID_DENOM: f64 = 512.0;

/// Neutral intermediate representation produced by [`DoclingAdapter`].
#[derive(Debug, Clone)]
pub(crate) struct ParsedDocument {
    pub(crate) pages: Vec<PageLayout>,
    pub(crate) blocks: Vec<ParsedBlock>,
    pub(crate) markdown: String,
}

/// One reading-order layout block extracted from a converted document.
#[derive(Debug, Clone)]
pub(crate) struct ParsedBlock {
    pub(crate) label: String,
    pub(crate) kind: ParsedBlockKind,
    pub(crate) layout: Option<SpanLayout>,
}

/// Content payload of a [`ParsedBlock`].
#[derive(Debug, Clone)]
pub(crate) enum ParsedBlockKind {
    Text(String),
    Table(TableData),
}

/// Marker type that deserializes strictly from a JSON object (`{ ... }`), rejecting primitives and arrays.
struct JsonObjectMarker;

impl<'de> Deserialize<'de> for JsonObjectMarker {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = JsonObjectMarker;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while map
                    .next_entry::<de::IgnoredAny, de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(JsonObjectMarker)
            }
        }

        deserializer.deserialize_map(ObjectVisitor)
    }
}

/// Lightweight probe verifying that raw JSON represents a DoclingDocument before invoking docling.
#[derive(Deserialize)]
struct DoclingJsonProbe {
    #[serde(default)]
    schema_name: Option<String>,
    #[serde(default)]
    body: Option<JsonObjectMarker>,
}

fn validate_docling_json_str(raw: &str) -> Result<()> {
    let probe: DoclingJsonProbe = json_loads(raw)?;
    let has_schema_name = probe.schema_name.as_deref() == Some("DoclingDocument");
    let has_body_object = probe.body.is_some();
    if !has_schema_name && !has_body_object {
        return Err(SpacyError::Serialization {
            format: "docling-json",
            message: String::from(
                "JSON payload is not a DoclingDocument (expected schema_name == \"DoclingDocument\" or a \"body\" object)",
            ),
        });
    }
    Ok(())
}

/// Opaque, `Send + Sync` wrapper around [`docling::DocumentConverter`].
pub(crate) struct DoclingAdapter {
    converter: DocumentConverter,
}

impl fmt::Debug for DoclingAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DoclingAdapter").finish_non_exhaustive()
    }
}

impl DoclingAdapter {
    /// Construct a new adapter backed by a default [`docling::DocumentConverter`].
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            converter: DocumentConverter::new(),
        }
    }

    /// Convert a [`LayoutInput`] into a neutral [`ParsedDocument`].
    pub(crate) fn convert(&self, input: LayoutInput<'_>) -> Result<ParsedDocument> {
        let source = match input {
            LayoutInput::Path(path) => build_source_from_path(path)?,
            LayoutInput::Bytes { data, filename } => build_source_from_bytes(filename, data)?,
            LayoutInput::Markdown(text) => {
                SourceDocument::from_bytes("document.md", InputFormat::Md, text.as_bytes().to_vec())
            }
            LayoutInput::Html(text) => SourceDocument::from_bytes(
                "document.html",
                InputFormat::Html,
                text.as_bytes().to_vec(),
            ),
            LayoutInput::DoclingJson(text) => {
                validate_docling_json_str(text)?;
                SourceDocument::from_bytes(
                    "document.json",
                    InputFormat::JsonDocling,
                    text.as_bytes().to_vec(),
                )
            }
        };

        let result = self
            .converter
            .convert(source)
            .map_err(map_conversion_error)?;
        Ok(extract_parsed_document(&result.document))
    }
}

fn build_source_from_path(path: &Path) -> Result<SourceDocument> {
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .ok_or_else(|| {
            SpacyError::InvalidInput(String::from("input path must include a valid file name"))
        })?;

    let bytes = std::fs::read(path)?;
    let mut source = build_source_from_bytes(filename, &bytes)?;
    source.path = Some(path.to_path_buf());
    Ok(source)
}

fn build_source_from_bytes(filename: &str, data: &[u8]) -> Result<SourceDocument> {
    let trimmed = filename.trim();
    if trimmed.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "filename must not be empty",
        )));
    }
    let ext = Path::new(trimmed)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|e| !e.is_empty())
        .ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "filename '{trimmed}' must include a supported file extension"
            ))
        })?;

    let format = InputFormat::from_extension(&ext).ok_or_else(|| {
        SpacyError::InvalidInput(format!(
            "unsupported document extension '.{ext}' for '{trimmed}'"
        ))
    })?;

    if !format.is_compiled_in() {
        return match format {
            InputFormat::Pdf | InputFormat::Image | InputFormat::MetsGbs => {
                Err(SpacyError::InvalidInput(format!(
                    "format '.{ext}' requires the optional 'pdf' feature on spacy-layout"
                )))
            }
            InputFormat::Audio | InputFormat::Video => Err(SpacyError::InvalidInput(format!(
                "audio/video format '.{ext}' is not supported by spacy-layout"
            ))),
            _ => Err(SpacyError::InvalidInput(format!(
                "document format '.{ext}' is not enabled in this build"
            ))),
        };
    }

    if format == InputFormat::JsonDocling {
        let text = std::str::from_utf8(data).map_err(|err| SpacyError::Serialization {
            format: "docling-json",
            message: format!("invalid UTF-8 in Docling JSON input: {err}"),
        })?;
        validate_docling_json_str(text)?;
    }

    Ok(SourceDocument::from_bytes(trimmed, format, data.to_vec()))
}

fn extract_parsed_document(doc: &DoclingDocument) -> ParsedDocument {
    let mut pages_map: BTreeMap<usize, PageLayout> = BTreeMap::new();
    collect_page_infos(&doc.nodes, &mut pages_map);

    let mut state = WalkState {
        pages_map: &pages_map,
        cur_page: None,
        blocks: Vec::new(),
    };
    walk_nodes(&doc.nodes, None, &mut state);

    let blocks = state.blocks;
    let pages: Vec<PageLayout> = pages_map.into_values().collect();
    let markdown = doc.export_to_markdown();
    ParsedDocument {
        pages,
        blocks,
        markdown,
    }
}

fn collect_page_infos(nodes: &[Node], pages_map: &mut BTreeMap<usize, PageLayout>) {
    for node in nodes {
        match node {
            Node::PageInfo {
                page_no,
                width,
                height,
            } => {
                pages_map.entry(*page_no).or_insert(PageLayout {
                    page_no: *page_no,
                    width: f64::from(*width),
                    height: f64::from(*height),
                });
            }
            Node::Group { children, .. } | Node::TrackItem { children, .. } => {
                collect_page_infos(children, pages_map);
            }
            Node::Commented { inner, .. }
            | Node::ScriptText { inner, .. }
            | Node::Located { inner, .. }
            | Node::Prov { inner, .. }
            | Node::Track { inner, .. } => {
                collect_page_infos(std::slice::from_ref(inner.as_ref()), pages_map);
            }
            _ => {}
        }
    }
}

struct WalkState<'a> {
    pages_map: &'a BTreeMap<usize, PageLayout>,
    cur_page: Option<usize>,
    blocks: Vec<ParsedBlock>,
}

fn walk_nodes(nodes: &[Node], active_layout: Option<&SpanLayout>, state: &mut WalkState<'_>) {
    for node in nodes {
        walk_node(node, active_layout, state);
    }
}

fn walk_node(node: &Node, active_layout: Option<&SpanLayout>, state: &mut WalkState<'_>) {
    match node {
        Node::PageInfo { page_no, .. } => {
            state.cur_page = Some(*page_no);
        }
        Node::Prov {
            page_no,
            bbox,
            bottom_left,
            inner,
            ..
        } => {
            state.cur_page = Some(*page_no);
            let span_layout = prov_to_span_layout(*page_no, *bbox, *bottom_left, state.pages_map);
            walk_node(inner, Some(&span_layout), state);
        }
        Node::Located { location, inner } => {
            let derived = if active_layout.is_some() {
                None
            } else {
                location_to_span_layout(*location, state.cur_page, state.pages_map)
            };
            let next_layout = match active_layout {
                Some(existing) => Some(existing),
                None => derived.as_ref(),
            };
            walk_node(inner, next_layout, state);
        }
        Node::Group {
            layer, children, ..
        } => {
            if is_body_layer(*layer) {
                walk_nodes(children, active_layout, state);
            }
        }
        Node::Commented { inner, .. }
        | Node::ScriptText { inner, .. }
        | Node::Track { inner, .. } => {
            walk_node(inner, active_layout, state);
        }
        Node::TrackItem { children, .. } => {
            walk_nodes(children, active_layout, state);
        }
        Node::Heading { level, text } => {
            let label = if *level == 1 {
                "title"
            } else {
                "section_header"
            };
            push_text_block(label, text, active_layout.cloned(), state);
        }
        Node::Paragraph { text }
        | Node::InlineGroup { md_text: text, .. }
        | Node::TextDump(text) => {
            push_text_block("text", text, active_layout.cloned(), state);
        }
        Node::ListItem {
            text,
            location,
            layer,
            ..
        } => {
            if is_body_layer(*layer) {
                let layout = resolve_layout(active_layout, *location, state);
                push_text_block("list_item", text, layout, state);
            }
        }
        Node::ListText { text, .. } | Node::CheckboxItem { text, .. } => {
            push_text_block("list_item", text, active_layout.cloned(), state);
        }
        Node::Code { text, .. } => {
            push_text_block("code", text, active_layout.cloned(), state);
        }
        Node::Formula {
            latex,
            orig,
            location,
        } => {
            let text = if !latex.is_empty() { latex } else { orig };
            let layout = resolve_layout(active_layout, *location, state);
            push_text_block("formula", text, layout, state);
        }
        Node::Caption { text, .. } => {
            push_text_block("caption", text, active_layout.cloned(), state);
        }
        Node::LabeledText { label, text, .. } => {
            let resolved_label = if label.trim().is_empty() {
                "text"
            } else {
                label.as_str()
            };
            push_text_block(resolved_label, text, active_layout.cloned(), state);
        }
        Node::Picture {
            caption: Some(text),
            ..
        } => {
            push_text_block("caption", text, active_layout.cloned(), state);
        }
        Node::Table(table) => {
            let layout = resolve_layout(active_layout, table.location, state);
            let data = convert_table(table);
            state.blocks.push(ParsedBlock {
                label: String::from("table"),
                kind: ParsedBlockKind::Table(data),
                layout,
            });
        }
        Node::Chart {
            table, location, ..
        } => {
            let layout = resolve_layout(active_layout, *location, state);
            let data = convert_table(table);
            state.blocks.push(ParsedBlock {
                label: String::from("table"),
                kind: ParsedBlockKind::Table(data),
                layout,
            });
        }
        Node::FieldRegion { items } => {
            for item in items {
                let mut parts = Vec::new();
                if let Some(ref k) = item.key
                    && !k.is_empty()
                {
                    parts.push(k.as_str());
                }
                if let Some(ref v) = item.value
                    && !v.is_empty()
                {
                    parts.push(v.as_str());
                }
                if !parts.is_empty() {
                    let combined = parts.join(": ");
                    push_text_block("text", &combined, active_layout.cloned(), state);
                }
            }
        }
        Node::Picture { caption: None, .. }
        | Node::Furniture { .. }
        | Node::PageFurniture { .. }
        | Node::FurnitureText { .. }
        | Node::DoclangOnly(_)
        | Node::CommentSection { .. }
        | Node::Anchor { .. }
        | Node::PageBreak
        | Node::ProvContinuation { .. }
        | Node::PictureChildren(_)
        | Node::KeyValueGraph { .. } => {}
    }
}

fn is_body_layer(layer: Option<ContentLayer>) -> bool {
    ContentLayers::BODY.contains(layer)
}

fn push_text_block(label: &str, text: &str, layout: Option<SpanLayout>, state: &mut WalkState<'_>) {
    if text.is_empty() {
        return;
    }
    state.blocks.push(ParsedBlock {
        label: label.to_string(),
        kind: ParsedBlockKind::Text(text.to_string()),
        layout,
    });
}

fn resolve_layout(
    active_layout: Option<&SpanLayout>,
    location: Option<[u16; 4]>,
    state: &WalkState<'_>,
) -> Option<SpanLayout> {
    if let Some(existing) = active_layout {
        return Some(existing.clone());
    }
    location.and_then(|loc| location_to_span_layout(loc, state.cur_page, state.pages_map))
}

fn prov_to_span_layout(
    page_no: usize,
    bbox: [f32; 4],
    bottom_left: bool,
    pages_map: &BTreeMap<usize, PageLayout>,
) -> SpanLayout {
    let l = f64::from(bbox[0]);
    let t = f64::from(bbox[1]);
    let r = f64::from(bbox[2]);
    let b = f64::from(bbox[3]);
    let width = (r - l).max(0.0);
    if bottom_left {
        let page_h = match pages_map.get(&page_no) {
            Some(page) => page.height,
            None => 0.0,
        };
        SpanLayout {
            x: l,
            y: page_h - t.max(b),
            width,
            height: (t - b).abs(),
            page_no,
        }
    } else {
        SpanLayout {
            x: l,
            y: t.min(b),
            width,
            height: (b - t).abs(),
            page_no,
        }
    }
}

fn location_to_span_layout(
    location: [u16; 4],
    cur_page: Option<usize>,
    pages_map: &BTreeMap<usize, PageLayout>,
) -> Option<SpanLayout> {
    let page_no = cur_page?;
    let page = pages_map.get(&page_no)?;
    let [x0, y0, x1, y1] = location;
    let x = f64::from(x0) * page.width / LOCATION_GRID_DENOM;
    let y = f64::from(y0) * page.height / LOCATION_GRID_DENOM;
    let x_end = f64::from(x1) * page.width / LOCATION_GRID_DENOM;
    let y_end = f64::from(y1) * page.height / LOCATION_GRID_DENOM;
    Some(SpanLayout {
        x,
        y,
        width: (x_end - x).max(0.0),
        height: (y_end - y).max(0.0),
        page_no,
    })
}

fn convert_table(table: &docling::Table) -> TableData {
    let derived;
    let raw_cells = match table.cells.as_deref() {
        Some(existing) if !existing.is_empty() => existing,
        _ => {
            derived = table.derive_cells();
            derived.as_slice()
        }
    };

    let cells: Vec<TableCell> = raw_cells
        .iter()
        .map(|c| TableCell {
            row_idx: c.start_row,
            col_idx: c.start_col,
            row_span: c.row_span.max(1),
            col_span: c.col_span.max(1),
            text: c.text.clone(),
            is_column_header: c.column_header,
            is_row_header: c.row_header,
        })
        .collect();

    let max_row_cols = table.rows.iter().map(Vec::len).max().unwrap_or(0);
    let max_cell_cols = cells
        .iter()
        .map(|c| c.col_idx + c.col_span)
        .max()
        .unwrap_or(0);
    let num_cols = max_row_cols.max(max_cell_cols);

    let header_rows = table.header_row_count().min(table.rows.len());
    let columns: Vec<String> = if header_rows == 0 || num_cols == 0 {
        Vec::new()
    } else if header_rows == 1 {
        let header = &table.rows[0];
        (0..num_cols)
            .map(|c| match header.get(c) {
                Some(s) => s.clone(),
                None => String::new(),
            })
            .collect()
    } else {
        (0..num_cols)
            .map(|c| {
                let mut parts: Vec<&str> = Vec::new();
                for row in &table.rows[..header_rows] {
                    if let Some(text) = row.get(c) {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() && parts.last().copied() != Some(trimmed) {
                            parts.push(trimmed);
                        }
                    }
                }
                parts.join(" ")
            })
            .collect()
    };

    let body_slice = &table.rows[header_rows..];
    let rows: Vec<Vec<String>> = body_slice
        .iter()
        .map(|row| {
            (0..num_cols)
                .map(|c| match row.get(c) {
                    Some(s) => s.clone(),
                    None => String::new(),
                })
                .collect()
        })
        .collect();

    let num_rows = rows.len();
    TableData {
        columns,
        rows,
        num_rows,
        num_cols,
        cells,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn adapter_is_send_sync_and_validates_docling_json() {
        assert_send_sync::<DoclingAdapter>();
        assert!(validate_docling_json_str("not json").is_err());
        assert!(validate_docling_json_str("{\"hello\": \"world\"}").is_err());
        assert!(validate_docling_json_str("{\"body\": 123}").is_err());
        assert!(validate_docling_json_str("{\"schema_name\": \"DoclingDocument\"}").is_ok());
        assert!(validate_docling_json_str("{\"body\": {\"children\": []}}").is_ok());
    }

    #[test]
    fn prov_bbox_converts_bottom_left_and_top_left_origins() {
        let mut pages = BTreeMap::new();
        pages.insert(
            1,
            PageLayout {
                page_no: 1,
                width: 612.0,
                height: 792.0,
            },
        );

        let bl = prov_to_span_layout(1, [72.0, 700.0, 540.0, 650.0], true, &pages);
        assert_eq!(bl.x, 72.0);
        assert_eq!(bl.y, 92.0);
        assert_eq!(bl.width, 468.0);
        assert_eq!(bl.height, 50.0);
        assert_eq!(bl.page_no, 1);

        let tl = prov_to_span_layout(1, [10.0, 20.0, 110.0, 70.0], false, &pages);
        assert_eq!(tl.x, 10.0);
        assert_eq!(tl.y, 20.0);
        assert_eq!(tl.width, 100.0);
        assert_eq!(tl.height, 50.0);
        assert_eq!(tl.page_no, 1);
    }
}
