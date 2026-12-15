//! Pure-Rust document layout and table data models with [`ExtValue`] round-trip support.

use serde::{Deserialize, Serialize};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::Result;

// DD:DQ-252 — Define six pure-Rust layout and table models with ExtValue serialization and no external DataFrame or serde_json::Value exposure.

/// Page dimensions in document units (typically PDF points, top-left origin).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageLayout {
    /// 1-based page number.
    pub page_no: usize,
    /// Page width.
    pub width: f64,
    /// Page height.
    pub height: f64,
}

impl PageLayout {
    /// Serialize this page layout into a neutral [`ExtValue`].
    pub fn to_ext_value(&self) -> Result<ExtValue> {
        ExtValue::from_serializable(self)
    }

    /// Reconstruct a [`PageLayout`] from an [`ExtValue`].
    pub fn from_ext_value(value: &ExtValue) -> Result<Self> {
        value.deserialize_as()
    }
}

/// Document-level layout metadata listing every page reported by the backend.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DocLayout {
    /// Ordered page metadata entries.
    pub pages: Vec<PageLayout>,
}

impl DocLayout {
    /// Create a [`DocLayout`] from an ordered vector of page descriptors.
    #[must_use]
    pub const fn new(pages: Vec<PageLayout>) -> Self {
        Self { pages }
    }

    /// Return `true` if no pages are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Return the number of recorded pages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    /// Look up page metadata by 1-based `page_no`.
    #[must_use]
    pub fn page(&self, page_no: usize) -> Option<&PageLayout> {
        self.pages.iter().find(|p| p.page_no == page_no)
    }

    /// Serialize this document layout into a neutral [`ExtValue`].
    pub fn to_ext_value(&self) -> Result<ExtValue> {
        ExtValue::from_serializable(self)
    }

    /// Reconstruct a [`DocLayout`] from an [`ExtValue`].
    pub fn from_ext_value(value: &ExtValue) -> Result<Self> {
        value.deserialize_as()
    }
}

/// Top-left-origin bounding box and 1-based page number attached to a layout [`spacy_core::Span`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanLayout {
    /// Left horizontal coordinate in page units.
    pub x: f64,
    /// Top vertical coordinate in page units (top-left origin).
    pub y: f64,
    /// Non-negative box width in page units.
    pub width: f64,
    /// Non-negative box height in page units.
    pub height: f64,
    /// 1-based page number containing this span.
    pub page_no: usize,
}

impl SpanLayout {
    /// Serialize this span layout into a neutral [`ExtValue`].
    pub fn to_ext_value(&self) -> Result<ExtValue> {
        ExtValue::from_serializable(self)
    }

    /// Reconstruct a [`SpanLayout`] from an [`ExtValue`].
    pub fn from_ext_value(value: &ExtValue) -> Result<Self> {
        value.deserialize_as()
    }
}

/// Rich cell metadata preserving row/column spans and header flags from the original table grid.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableCell {
    /// 0-based anchor row index in the full source grid.
    pub row_idx: usize,
    /// 0-based anchor column index in the full source grid.
    pub col_idx: usize,
    /// Number of rows spanned by this cell (`>= 1`).
    pub row_span: usize,
    /// Number of columns spanned by this cell (`>= 1`).
    pub col_span: usize,
    /// Text content of this cell.
    pub text: String,
    /// Whether this cell belongs to a column header band.
    pub is_column_header: bool,
    /// Whether this cell belongs to a row header band.
    pub is_row_header: bool,
}

impl TableCell {
    /// Serialize this table cell into a neutral [`ExtValue`].
    pub fn to_ext_value(&self) -> Result<ExtValue> {
        ExtValue::from_serializable(self)
    }

    /// Reconstruct a [`TableCell`] from an [`ExtValue`].
    pub fn from_ext_value(value: &ExtValue) -> Result<Self> {
        value.deserialize_as()
    }
}

/// Pure-Rust structured table model replacing `pandas.DataFrame` on `span._.data`.
///
/// `columns` holds extracted column header labels, `rows` holds dense body rows of
/// length `num_cols`, `num_rows` equals `rows.len()`, and `cells` preserves full
/// grid coordinates including merged cell spans (`row_span`, `col_span`) and header flags.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableData {
    /// Column header labels (empty when no column header row is present).
    pub columns: Vec<String>,
    /// Dense body rows, each padded to `num_cols`.
    pub rows: Vec<Vec<String>>,
    /// Number of body rows (`rows.len()`).
    pub num_rows: usize,
    /// Number of columns.
    pub num_cols: usize,
    /// Rich per-cell records from the full table grid (including header and merged cells).
    pub cells: Vec<TableCell>,
}

impl TableData {
    /// Return `true` if this table contains no columns, body rows, or cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty() && self.columns.is_empty() && self.cells.is_empty()
    }

    /// Return `(num_rows, num_cols)` of the body grid.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.num_rows, self.num_cols)
    }

    /// Return the text of body cell `(row, col)`, if in bounds.
    #[must_use]
    pub fn cell(&self, row: usize, col: usize) -> Option<&str> {
        self.rows.get(row)?.get(col).map(String::as_str)
    }

    /// Return body row `row`, if in bounds.
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&[String]> {
        self.rows.get(row).map(Vec::as_slice)
    }

    /// Return all body values in column `col`, or `None` if `col >= num_cols`.
    #[must_use]
    pub fn column(&self, col: usize) -> Option<Vec<&str>> {
        if col >= self.num_cols {
            return None;
        }
        let mut out = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let val = match row.get(col) {
                Some(s) => s.as_str(),
                None => "",
            };
            out.push(val);
        }
        Some(out)
    }

    /// Render this table as GitHub-Flavored Markdown.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        if self.num_cols == 0 {
            return String::new();
        }
        let mut lines = Vec::with_capacity(self.rows.len() + 2);
        let header: Vec<String> = if self.columns.is_empty() {
            vec![String::new(); self.num_cols]
        } else {
            (0..self.num_cols)
                .map(|c| {
                    let raw = match self.columns.get(c) {
                        Some(s) => s.as_str(),
                        None => "",
                    };
                    escape_markdown_cell(raw)
                })
                .collect()
        };
        lines.push(format!("| {} |", header.join(" | ")));
        let sep = vec!["---"; self.num_cols];
        lines.push(format!("| {} |", sep.join(" | ")));
        for row in &self.rows {
            let cells: Vec<String> = (0..self.num_cols)
                .map(|c| {
                    let raw = match row.get(c) {
                        Some(s) => s.as_str(),
                        None => "",
                    };
                    escape_markdown_cell(raw)
                })
                .collect();
            lines.push(format!("| {} |", cells.join(" | ")));
        }
        lines.join("\n")
    }

    /// Render this table as RFC 4180 CSV (header row first when `columns` is non-empty).
    #[must_use]
    pub fn to_csv(&self) -> String {
        if self.num_cols == 0 {
            return String::new();
        }
        let mut lines = Vec::with_capacity(self.rows.len() + usize::from(!self.columns.is_empty()));
        if !self.columns.is_empty() {
            let line: Vec<String> = (0..self.num_cols)
                .map(|c| {
                    let raw = match self.columns.get(c) {
                        Some(s) => s.as_str(),
                        None => "",
                    };
                    escape_csv_cell(raw)
                })
                .collect();
            lines.push(line.join(","));
        }
        for row in &self.rows {
            let line: Vec<String> = (0..self.num_cols)
                .map(|c| {
                    let raw = match row.get(c) {
                        Some(s) => s.as_str(),
                        None => "",
                    };
                    escape_csv_cell(raw)
                })
                .collect();
            lines.push(line.join(","));
        }
        lines.join("\n")
    }

    /// Serialize this table into a neutral [`ExtValue`].
    pub fn to_ext_value(&self) -> Result<ExtValue> {
        ExtValue::from_serializable(self)
    }

    /// Reconstruct a [`TableData`] from an [`ExtValue`].
    pub fn from_ext_value(value: &ExtValue) -> Result<Self> {
        value.deserialize_as()
    }
}

/// Token-index range reference `[start, end)` representing a [`spacy_core::Span`] inside computed [`ExtValue`] properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpanRef {
    /// Inclusive start token index.
    pub start: usize,
    /// Exclusive end token index.
    pub end: usize,
}

impl SpanRef {
    /// Construct a [`SpanRef`] for token range `[start, end)`.
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Serialize this span reference into a neutral [`ExtValue`].
    pub fn to_ext_value(&self) -> Result<ExtValue> {
        ExtValue::from_serializable(self)
    }

    /// Reconstruct a [`SpanRef`] from an [`ExtValue`].
    pub fn from_ext_value(value: &ExtValue) -> Result<Self> {
        value.deserialize_as()
    }
}

fn escape_markdown_cell(text: &str) -> String {
    text.replace('\r', "")
        .replace('\n', " ")
        .replace('|', "\\|")
}

fn escape_csv_cell(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn layout_models_are_send_sync_and_roundtrip_ext_value() {
        assert_send_sync::<PageLayout>();
        assert_send_sync::<DocLayout>();
        assert_send_sync::<SpanLayout>();
        assert_send_sync::<TableCell>();
        assert_send_sync::<TableData>();
        assert_send_sync::<SpanRef>();

        let page = PageLayout {
            page_no: 1,
            width: 612.0,
            height: 792.0,
        };
        assert_eq!(
            PageLayout::from_ext_value(&page.to_ext_value().unwrap()).unwrap(),
            page
        );

        let doc_layout = DocLayout::new(vec![page.clone()]);
        assert_eq!(doc_layout.len(), 1);
        assert!(!doc_layout.is_empty());
        assert_eq!(doc_layout.page(1), Some(&page));
        assert_eq!(
            DocLayout::from_ext_value(&doc_layout.to_ext_value().unwrap()).unwrap(),
            doc_layout
        );

        let span_layout = SpanLayout {
            x: 10.0,
            y: 20.5,
            width: 300.0,
            height: 45.25,
            page_no: 1,
        };
        assert_eq!(
            SpanLayout::from_ext_value(&span_layout.to_ext_value().unwrap()).unwrap(),
            span_layout
        );

        let cell = TableCell {
            row_idx: 0,
            col_idx: 0,
            row_span: 1,
            col_span: 2,
            text: String::from("Merged"),
            is_column_header: true,
            is_row_header: false,
        };
        assert_eq!(
            TableCell::from_ext_value(&cell.to_ext_value().unwrap()).unwrap(),
            cell
        );

        let table = TableData {
            columns: vec![String::from("Item"), String::from("Note")],
            rows: vec![vec![String::from("A|B"), String::from("a, \"quoted\"")]],
            num_rows: 1,
            num_cols: 2,
            cells: vec![cell],
        };
        assert_eq!(table.shape(), (1, 2));
        assert_eq!(table.cell(0, 0), Some("A|B"));
        assert_eq!(
            table.row(0),
            Some(&[String::from("A|B"), String::from("a, \"quoted\"")][..])
        );
        assert_eq!(table.column(1), Some(vec!["a, \"quoted\""]));
        assert_eq!(table.column(2), None);
        assert_eq!(
            table.to_markdown(),
            "| Item | Note |\n| --- | --- |\n| A\\|B | a, \"quoted\" |"
        );
        assert_eq!(table.to_csv(), "Item,Note\nA|B,\"a, \"\"quoted\"\"\"");
        assert_eq!(
            TableData::from_ext_value(&table.to_ext_value().unwrap()).unwrap(),
            table
        );

        let sref = SpanRef::new(2, 5);
        assert_eq!(
            SpanRef::from_ext_value(&sref.to_ext_value().unwrap()).unwrap(),
            sref
        );
    }
}
