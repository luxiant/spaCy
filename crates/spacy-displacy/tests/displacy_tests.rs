//! Unit and integration tests for `crates/spacy-displacy` (`DQ-216`, `DQ-217`, `DQ-218`).

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::str::FromStr;
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::{Doc, ExtValue, SpanGroup, SpanRecord, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_displacy::{
    DEFAULT_LABEL_COLORS, DepRenderer, DisplacyServer, DisplacyStyle, EntRenderer, ManualDepArc,
    ManualDepData, ManualDepWord, ManualEntData, ManualEntSpan, ManualRenderData, ManualSpanData,
    ManualSpanItem, RenderOptions, ServeOptions, SpanRenderer, render_doc, render_docs,
    render_manual, render_manual_json, render_span,
};

fn build_parsed_doc() -> Doc {
    let vocab = Arc::new(Vocab::new());
    let mut doc = Doc::from_words(
        Arc::clone(&vocab),
        &["The", "quick", "fox", "jumps", "."],
        Some(&[true, true, true, false, false]),
    )
    .unwrap();
    let pos_vals = [Pos::Det, Pos::Adj, Pos::Noun, Pos::Verb, Pos::Punct];
    let tag_vals = ["DT", "JJ", "NN", "VBZ", "."];
    let lemma_vals = ["the", "quick", "fox", "jump", "."];
    let dep_vals = ["det", "amod", "nsubj", "ROOT", "punct"];
    let head_vals = [2usize, 2, 3, 3, 3];
    for i in 0..5 {
        let mut t = doc.token_mut(i).unwrap();
        t.set_pos(pos_vals[i]);
        t.set_tag_str(tag_vals[i]).unwrap();
        t.set_lemma_str(lemma_vals[i]).unwrap();
        t.set_dep_str(dep_vals[i]).unwrap();
    }
    for (i, &h) in head_vals.iter().enumerate() {
        doc.set_head(i, h).unwrap();
    }
    doc
}

#[test]
fn renderers_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DepRenderer>();
    assert_send_sync::<EntRenderer>();
    assert_send_sync::<SpanRenderer>();
    assert_send_sync::<RenderOptions>();
    assert_send_sync::<ManualRenderData>();
}

#[test]
fn style_from_str_rejects_unknown_with_e087() {
    assert_eq!(DisplacyStyle::from_str("dep").unwrap(), DisplacyStyle::Dep);
    assert_eq!(DisplacyStyle::from_str("ent").unwrap(), DisplacyStyle::Ent);
    assert_eq!(
        DisplacyStyle::from_str("span").unwrap(),
        DisplacyStyle::Span
    );
    let err = DisplacyStyle::from_str("bogus").unwrap_err();
    assert_eq!(err.code(), Some("E087"));
}

#[test]
fn dep_renderer_handles_standard_compact_punct_phrases_lemma_and_empty() {
    let doc = build_parsed_doc();

    // Default (collapse_punct = true) merges "." into "jumps".
    let svg = render_doc(&doc, DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(svg.contains("<svg "));
    assert!(svg.contains("jumps."));
    assert!(svg.contains("nsubj"));
    assert!(svg.contains(" C"));

    // Compact polyline + fine_grained + add_lemma + collapse_phrases.
    let opts = RenderOptions {
        compact: true,
        fine_grained: true,
        add_lemma: true,
        collapse_phrases: true,
        collapse_punct: false,
        page: true,
        minify: true,
        ..RenderOptions::default()
    };
    let html = render_doc(&doc, DisplacyStyle::Dep, &opts).unwrap();
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(!html.contains('\n'));
    assert!(html.contains("The quick fox"));
    assert!(html.contains("displacy-lemma"));
    assert!(html.contains("VBZ"));
    // Compact mode uses straight polyline instead of Cubic Bezier `C` in arc paths.
    let compact_arc = DepRenderer::new(&opts).get_arc(62.0, 100.0, 75.0, 200.0);
    assert!(!compact_arc.contains('C'));
    assert!(compact_arc.starts_with("M62,100 62,75 200,75 200,100"));

    // Empty doc renders valid SVG without panicking.
    let empty = Doc::new(Arc::new(Vocab::new()));
    let empty_svg = render_doc(&empty, DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(empty_svg.contains("<svg "));

    // Span rendering works via render_span.
    let sp = doc.slice(0, 3).unwrap();
    let span_svg = render_span(&sp, DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(span_svg.contains("fox"));
}

#[test]
fn ent_and_span_renderers_cover_colors_overlap_title_and_kb_links() {
    assert_eq!(DEFAULT_LABEL_COLORS.len(), 18);

    let vocab = Arc::new(Vocab::new());
    let mut doc = Doc::from_words(
        Arc::clone(&vocab),
        &["Apple", "is", "in", "New", "York"],
        Some(&[true, true, true, true, false]),
    )
    .unwrap();
    let org_id = vocab.strings().add("ORG").unwrap();
    let gpe_id = vocab.strings().add("GPE").unwrap();
    let q312 = vocab.strings().add("Q312").unwrap();
    let mut ent1 = SpanRecord::with_label(0, 1, org_id);
    ent1.kb_id = q312;
    let ent2 = SpanRecord::with_label(3, 5, gpe_id);
    doc.set_ents(&[ent1, ent2], spacy_core::SetEntsDefault::Outside)
        .unwrap();
    doc.user_data_mut().insert(
        UserDataKey::Custom(String::from("title")),
        ExtValue::String(String::from("Demo Title")),
    );

    let mut colors = BTreeMap::new();
    colors.insert(String::from("ORG"), String::from("#123456"));
    let opts = RenderOptions {
        colors,
        kb_url_template: Some(String::from("https://www.wikidata.org/wiki/{}")),
        ..RenderOptions::default()
    };
    let html = render_doc(&doc, DisplacyStyle::Ent, &opts).unwrap();
    assert!(html.contains("<h2 style=\"margin: 0\">Demo Title</h2>"));
    assert!(html.contains("#123456"));
    assert!(html.contains("#feca74"));
    assert!(html.contains("https://www.wikidata.org/wiki/Q312"));
    assert!(html.contains("New York"));

    // Overlapping spans on doc.spans["sc"].
    let mut sg = SpanGroup::new("sc");
    sg.push(SpanRecord::with_label(0, 5, org_id));
    sg.push(SpanRecord::with_label(0, 1, gpe_id));
    sg.push(SpanRecord::with_label(3, 5, gpe_id));
    doc.set_span_group("sc", sg).unwrap();

    let span_html = render_doc(&doc, DisplacyStyle::Span, &RenderOptions::default()).unwrap();
    assert!(span_html.contains("class=\"spans\""));
    // Longer span occupies slot 1 (top: 40px), overlapping shorter span stacks at slot 2 (top: 57px).
    assert!(span_html.contains("top: 40px"));
    assert!(span_html.contains("top: 57px"));

    // Multi-doc page output wraps each doc in <figure>.
    let multi = render_docs(
        &[&doc, &doc],
        DisplacyStyle::Ent,
        &RenderOptions {
            page: true,
            ..RenderOptions::default()
        },
    )
    .unwrap();
    assert_eq!(multi.matches("<figure ").count(), 2);
}

#[test]
fn xss_injection_and_dangerous_kb_url_schemes_are_blocked() {
    let ent_data = ManualRenderData::Ent(ManualEntData {
        text: String::from("<script>alert('xss')</script> & \"quote\""),
        ents: vec![ManualEntSpan {
            start: 0,
            end: 29,
            label: String::from("<img src=x onerror=alert(1)>"),
            kb_id: String::from("<b>Q1</b>"),
            kb_url: String::from("  JaVaScRiPt:alert('boom')"),
        }],
        title: Some(String::from("<svg onload=alert(1)>")),
        settings: Default::default(),
    });
    let html = render_manual(&[ent_data], DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
    assert!(!html.contains("<script>"));
    assert!(!html.contains("<img "));
    assert!(!html.contains("<svg onload"));
    assert!(!html.to_ascii_lowercase().contains("javascript:"));
    assert!(html.contains("&lt;script&gt;"));
    assert!(html.contains("href=\"#\""));

    let span_data = ManualRenderData::Span(ManualSpanData {
        text: String::from("<b>hi</b>"),
        tokens: vec![String::from("<b>hi</b>")],
        spans: vec![ManualSpanItem {
            start_token: 0,
            end_token: 1,
            label: String::from("X\"'<>"),
            kb_id: String::from("Q2"),
            kb_url: String::from("data:text/html,<script>1</script>"),
        }],
        title: None,
        settings: Default::default(),
    });
    let span_html =
        render_manual(&[span_data], DisplacyStyle::Span, &RenderOptions::default()).unwrap();
    assert!(!span_html.contains("<b>hi</b>"));
    assert!(!span_html.to_ascii_lowercase().contains("data:text/html"));
    assert!(span_html.contains("href=\"#\""));

    let dep_data = ManualRenderData::Dep(ManualDepData {
        words: vec![
            ManualDepWord {
                text: String::from("<a&'\"b>"),
                tag: String::from("<TAG>"),
                lemma: Some(String::from("<LEM>")),
            },
            ManualDepWord {
                text: String::from("root"),
                tag: String::from("VERB"),
                lemma: Some(String::from("root")),
            },
        ],
        arcs: vec![ManualDepArc {
            start: 0,
            end: 1,
            label: String::from("<dep>"),
            dir: String::from("left"),
        }],
        title: Some(String::from("<title>")),
        settings: Default::default(),
    });
    let dep_svg =
        render_manual(&[dep_data], DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(!dep_svg.contains("<TAG>"));
    assert!(!dep_svg.contains("<LEM>"));
    assert!(!dep_svg.contains("<dep>"));
    assert!(dep_svg.contains("&lt;TAG&gt;"));
    assert!(dep_svg.contains("&lt;LEM&gt;"));
    assert!(dep_svg.contains("&lt;dep&gt;"));
}

#[test]
fn manual_json_and_error_codes_e096_e157() {
    let json = r#"{"text": "Apple Inc.", "ents": [{"start": 0, "end": 10, "label": "ORG"}]}"#;
    let html = render_manual_json(json, DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
    assert!(html.contains("Apple Inc."));
    assert!(html.contains("ORG"));

    // Variant mismatch -> E096.
    let err = render_manual(
        &[ManualRenderData::Ent(ManualEntData::default())],
        DisplacyStyle::Dep,
        &RenderOptions::default(),
    )
    .unwrap_err();
    assert_eq!(err.code(), Some("E096"));

    // Negative arc index -> E157.
    let neg_dep = ManualRenderData::Dep(ManualDepData {
        words: vec![ManualDepWord {
            text: String::from("a"),
            tag: String::from("X"),
            lemma: None,
        }],
        arcs: vec![ManualDepArc {
            start: -1,
            end: 0,
            label: String::from("dep"),
            dir: String::from("left"),
        }],
        title: None,
        settings: Default::default(),
    });
    let err = render_manual(&[neg_dep], DisplacyStyle::Dep, &RenderOptions::default()).unwrap_err();
    assert_eq!(err.code(), Some("E157"));
}

fn send_http(addr: std::net::SocketAddr, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    response
}

#[test]
fn displacy_server_serves_200_404_405_and_handles_port_conflicts() {
    let doc = build_parsed_doc();
    let server = DisplacyServer::start_docs(
        &[&doc],
        DisplacyStyle::Dep,
        &RenderOptions::default(),
        &ServeOptions {
            host: String::from("127.0.0.1"),
            port: 0,
            auto_select_port: false,
        },
    )
    .unwrap();
    let addr = server.local_addr();
    assert!(server.url().starts_with("http://127.0.0.1:"));

    let r_root = send_http(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r_root.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(r_root.contains("<!DOCTYPE html>"));
    assert!(r_root.contains("<svg "));

    let r_index = send_http(addr, "GET /index.html HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r_index.starts_with("HTTP/1.1 200 OK\r\n"));

    let r_404 = send_http(addr, "GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r_404.starts_with("HTTP/1.1 404 Not Found\r\n"));

    let r_405 = send_http(addr, "POST / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r_405.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"));

    server.shutdown();

    // Port conflict: auto_select_port = false -> E1050; auto_select_port = true -> binds next free port.
    let occupied = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let busy_port = occupied.local_addr().unwrap().port();

    let err = DisplacyServer::start(
        String::from("<html></html>"),
        &ServeOptions {
            host: String::from("127.0.0.1"),
            port: busy_port,
            auto_select_port: false,
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), Some("E1050"));

    let fallback_server = DisplacyServer::start(
        String::from("<html>ok</html>"),
        &ServeOptions {
            host: String::from("127.0.0.1"),
            port: busy_port,
            auto_select_port: true,
        },
    )
    .unwrap();
    assert!(fallback_server.local_addr().port() > busy_port);
    fallback_server.shutdown();
    drop(occupied);
}

#[test]
fn displacy_server_enforces_header_cap_431_and_concurrency_cap_503() {
    use spacy_displacy::{MAX_CONCURRENT_CONNECTIONS, MAX_REQUEST_HEADER_BYTES};

    fn send_http_allow_reset(addr: std::net::SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        let _ = stream.write_all(request.as_bytes());
        let _ = stream.flush();
        let mut out = Vec::new();
        let mut buf = [0u8; 1024];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => out.extend_from_slice(&buf[..n]),
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
                    ) =>
                {
                    break;
                }
                Err(err) => panic!("unexpected read error: {err}"),
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    let server = DisplacyServer::start(
        String::from("<!DOCTYPE html><html><body>ok</body></html>"),
        &ServeOptions {
            host: String::from("127.0.0.1"),
            port: 0,
            auto_select_port: false,
        },
    )
    .unwrap();
    let addr = server.local_addr();

    // 1. Oversized request header (> 16 KiB) -> 431 Request Header Fields Too Large.
    let big_value = "a".repeat(MAX_REQUEST_HEADER_BYTES + 256);
    let oversized_req =
        format!("GET / HTTP/1.1\r\nHost: localhost\r\nX-Large: {big_value}\r\n\r\n");
    let r_431 = send_http_allow_reset(addr, &oversized_req);
    assert!(
        r_431.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"),
        "expected 431 response, got: {r_431}"
    );

    // 2. Occupy all MAX_CONCURRENT_CONNECTIONS (16) slots with slow partial HTTP connections.
    let mut held: Vec<TcpStream> = Vec::with_capacity(MAX_CONCURRENT_CONNECTIONS);
    for _ in 0..MAX_CONCURRENT_CONNECTIONS {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(b"GET / HTTP/1.1\r\n").unwrap();
        s.flush().unwrap();
        held.push(s);
    }

    // Give the accept loop a brief moment to accept and spawn workers for all 16 sockets.
    let mut got_503 = false;
    for _ in 0..25 {
        let resp = send_http_allow_reset(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        if resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n") {
            got_503 = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(
        got_503,
        "expected 503 Service Unavailable when all {MAX_CONCURRENT_CONNECTIONS} slots are occupied"
    );

    // 3. Release all held connections and verify slots recover for subsequent 200 OK requests.
    held.clear();
    let mut recovered = false;
    for _ in 0..25 {
        let resp = send_http(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        if resp.starts_with("HTTP/1.1 200 OK\r\n") {
            recovered = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(
        recovered,
        "expected server to recover and serve 200 OK after concurrent connections closed"
    );

    server.shutdown();
}
