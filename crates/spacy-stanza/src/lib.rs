//! Independent MIT Stanford Stanza [`spacy_language::tokenizer::DocTokenizer`]
//! adapter crate for `spacy-resf`.
//!
//! Wraps the pure-Rust `stanza-resf` pipeline engine behind opaque types
//! ([`StanzaTokenizer`], [`StanzaOptions`], [`StanzaDownloadMethod`],
//! [`StanzaDownloadSummary`]) and [`spacy_infra::error::SpacyError`], keeping
//! external engine types private while providing offline non-neural pipelines
//! ([`load_offline_pretokenized`]) and CoNLL-U conversion ([`conllu_to_doc`]).
//!
//! # Quick Start
//!
//! ## Offline Pretokenized Pipeline
//!
//! ```rust
//! use spacy_stanza::load_offline_pretokenized;
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let nlp = load_offline_pretokenized("en")?;
//! let doc = nlp.call("Cats sleep")?;
//! assert_eq!(doc.len(), 2);
//! assert_eq!(doc.get(0).map(|t| t.text()), Some("Cats"));
//! # Ok(())
//! # }
//! ```
//!
//! ## Loading Local Stanza Resources
//!
//! ```rust,no_run
//! use spacy_stanza::{StanzaDownloadMethod, StanzaOptions, load_pipeline_with_options};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let options = StanzaOptions::new("en")
//!     .with_dir("stanza_resources")
//!     .with_download_method(StanzaDownloadMethod::None);
//! let nlp = load_pipeline_with_options(options)?;
//! let doc = nlp.call("Stanford University is in California.")?;
//! assert!(!doc.is_empty());
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

// DD:DQ-244 — Isolate crates/spacy-stanza with unidirectional core dependencies and default CPU-only stanza-resf features.
// DD:DQ-370 — Bundle root MIT LICENSE in this independent satellite crate archive via include "/LICENSE".
// DD:DQ-245 — Wrap stanza-resf behind opaque StanzaTokenizer (DocTokenizer + Send + Sync), StanzaOptions, and offline non-neural path.
// DD:DQ-246 — Map Stanza UD annotations and NER doc.ents in strict 4-stage order with MWT span alignment.
// DD:DQ-247 — Provide load_pipeline* helpers, explicit register_stanza_registries, and isolated download_model wrapper.

mod error;
mod mapping;
mod options;
mod registry;
mod tokenizer;

pub use mapping::{MAX_CONLLU_INPUT_BYTES, conllu_to_doc};
pub use options::{StanzaDownloadMethod, StanzaDownloadSummary, StanzaOptions};
pub use registry::{
    STANZA_TOKENIZER_FACTORY, download_model, load_offline_pretokenized, load_pipeline,
    load_pipeline_with_options, register_stanza_registries,
};
pub use tokenizer::StanzaTokenizer;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use spacy_core::parts_of_speech::Pos;
    use spacy_core::vocab::Vocab;
    use spacy_infra::config::Config;
    use spacy_infra::error::SpacyError;
    use spacy_infra::registry::RegistryHub;
    use spacy_language::language::{FromConfigOptions, Language};
    use spacy_language::tokenizer::DocTokenizer;
    use spacy_rules::{builtin_factory_registry, builtin_language_registry};
    use stanza_resf::{Document, Sentence, Span as StanzaSpan, Token, TokenId, Word, WordId};

    use super::*;
    use crate::mapping::stanza_doc_to_spacy_doc;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn types_are_send_and_sync_and_download_method_defaults_to_reuse_resources() {
        assert_send_sync::<StanzaDownloadMethod>();
        assert_send_sync::<StanzaOptions>();
        assert_send_sync::<StanzaDownloadSummary>();
        assert_send_sync::<StanzaTokenizer>();

        assert_eq!(
            StanzaDownloadMethod::default(),
            StanzaDownloadMethod::ReuseResources
        );
        assert_eq!(StanzaDownloadMethod::None.to_string(), "none");
        assert_eq!(
            StanzaDownloadMethod::ReuseResources.to_string(),
            "reuse_resources"
        );
        assert_eq!(
            StanzaDownloadMethod::DownloadResources.to_string(),
            "download_resources"
        );
        assert_eq!(
            "reuse_resources".parse::<StanzaDownloadMethod>().unwrap(),
            StanzaDownloadMethod::ReuseResources
        );
        assert!(matches!(
            "bogus".parse::<StanzaDownloadMethod>(),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn offline_pretokenized_tokenizer_runs_real_stanza_processors_and_enforces_contracts() {
        let vocab = Arc::new(Vocab::new());
        let tok = StanzaTokenizer::from_offline_pretokenized(Arc::clone(&vocab), "en").unwrap();

        assert!(!tok.is_serializable());
        assert!(tok.is_offline_pretokenized());
        assert!(matches!(
            tok.explain("Cats sleep"),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            tok.to_bytes(&[]),
            Err(SpacyError::Serialization { .. })
        ));

        let empty = tok.tokenize("  \n\t ").unwrap();
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.text(), "");

        let doc = tok.tokenize("Cats sleep\nDogs bark").unwrap();
        assert_eq!(doc.len(), 4);
        assert_eq!(doc.sents().unwrap().len(), 2);
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "Cats");
        assert_eq!(doc.get(3).unwrap().lemma_().unwrap().as_ref(), "bark");

        let batch = tok.tokenize_batch(&["Alpha beta", "  ", "Gamma"]).unwrap();
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].len(), 2);
        assert_eq!(batch[1].len(), 0);
        assert_eq!(batch[2].len(), 1);
    }

    #[test]
    fn conllu_to_doc_maps_ud_custom_upos_mwt_and_ner_ents() {
        let vocab = Arc::new(Vocab::new());
        let conllu = concat!(
            "# sent_id = 1\n",
            "# text = Barack Obama visited Stanford.\n",
            "1\tBarack\tBarack\tPROPN\tNNP\tNumber=Sing\t3\tnsubj\t_\tNER=B-PERSON\n",
            "2\tObama\tObama\tPROPN\tNNP\tNumber=Sing\t1\tflat\t_\tNER=E-PERSON\n",
            "3\tvisited\tvisit\tVERB\tVBD\tTense=Past\t0\troot\t_\tNER=O\n",
            "4\tStanford\tStanford\tCUSTOM_UPOS\tNNP\tNumber=Sing\t3\tobj\t_\tSpaceAfter=No|NER=S-ORG\n",
            "5\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\tNER=O\n",
            "\n",
            "# sent_id = 2\n",
            "1\tHe\the\tPRON\tPRP\tCase=Nom\t2\tnsubj\t_\tNER=O\n",
            "2\tsmiled\tsmile\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No|NER=O\n",
            "3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\tNER=O\n",
            "\n",
        );

        let doc = conllu_to_doc(Arc::clone(&vocab), conllu).unwrap();
        assert_eq!(doc.len(), 8);
        assert_eq!(doc.sents().unwrap().len(), 2);
        assert_eq!(doc.get(3).unwrap().pos(), Pos::X);
        assert_eq!(doc.get(3).unwrap().whitespace_(), "");
        assert_eq!(doc.get(2).unwrap().head().i(), 2);
        assert_eq!(doc.get(2).unwrap().dep_().unwrap().as_ref(), "root");
        assert_eq!(doc.get(6).unwrap().head().i(), 6);

        let ents = doc.ents();
        assert_eq!(ents.len(), 2);
        assert_eq!(ents[0].text(), "Barack Obama");
        assert_eq!(ents[0].label_().unwrap().as_ref(), "PERSON");
        assert_eq!(ents[0].start(), 0);
        assert_eq!(ents[0].end(), 2);
        assert_eq!(ents[1].text(), "Stanford");
        assert_eq!(ents[1].label_().unwrap().as_ref(), "ORG");
        assert_eq!(ents[1].start(), 3);
        assert_eq!(ents[1].end(), 4);
    }

    #[test]
    fn mwt_entity_span_alignment_and_invalid_spans_and_heads_are_validated() {
        let vocab = Arc::new(Vocab::new());

        // MWT token 1-2 ("del" -> "de" + "el") followed by single token 3 ("Prado") inside ORG span [0..2) tokens -> [0..3) words.
        let mut w1 = Word::new(WordId::single(1).unwrap(), "de");
        w1.set_upos(Some("ADP".to_string()));
        w1.set_head(Some(3));
        w1.set_deprel(Some("case".to_string()));
        let mut w2 = Word::new(WordId::single(2).unwrap(), "el");
        w2.set_upos(Some("DET".to_string()));
        w2.set_head(Some(3));
        w2.set_deprel(Some("det".to_string()));
        let mut mwt = Token::new(TokenId::range(1, 2).unwrap(), "del", vec![w1, w2]).unwrap();
        mwt.set_ner(Some("B-ORG".to_string()));

        let mut w3 = Word::new(WordId::single(3).unwrap(), "Prado");
        w3.set_upos(Some("PROPN".to_string()));
        w3.set_head(Some(0));
        w3.set_deprel(Some("root".to_string()));
        let mut t3 = Token::from_word(w3).unwrap();
        t3.set_ner(Some("E-ORG".to_string()));

        let mut sent = Sentence::new(vec![mwt, t3]);
        sent.build_ents().unwrap();
        let stanza_doc = Document::new(vec![sent]);

        let doc = stanza_doc_to_spacy_doc(Arc::clone(&vocab), &stanza_doc).unwrap();
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.get(0).unwrap().whitespace_(), "");
        assert_eq!(doc.get(1).unwrap().whitespace_(), " ");
        let ents = doc.ents();
        assert_eq!(ents.len(), 1);
        assert_eq!(ents[0].start(), 0);
        assert_eq!(ents[0].end(), 3);
        assert_eq!(ents[0].label_().unwrap().as_ref(), "ORG");

        // Overlapping spans must be rejected strictly (E1010).
        let mut bad_sent = Sentence::new(vec![
            Token::from_word(Word::new(WordId::single(1).unwrap(), "Alpha")).unwrap(),
            Token::from_word(Word::new(WordId::single(2).unwrap(), "Beta")).unwrap(),
        ]);
        bad_sent.set_ents(vec![
            StanzaSpan::new("Alpha Beta", "ORG", None, None, 0..2),
            StanzaSpan::new("Beta", "PER", None, None, 1..2),
        ]);
        let bad_overlap_doc = Document::new(vec![bad_sent]);
        let overlap_err =
            stanza_doc_to_spacy_doc(Arc::clone(&vocab), &bad_overlap_doc).unwrap_err();
        assert!(matches!(
            overlap_err,
            SpacyError::Domain { code: "E1010", .. }
        ));

        // Out-of-bounds head must be rejected with InvalidInput.
        let bad_head = "1\tHello\thello\tINTJ\tUH\t_\t50\troot\t_\t_\n\n";
        let head_err = conllu_to_doc(Arc::clone(&vocab), bad_head).unwrap_err();
        assert!(matches!(head_err, SpacyError::InvalidInput(_)));
        assert!(!head_err.to_string().contains("DD:"));
    }

    #[test]
    fn registry_rejects_empty_lang_and_missing_model_directory_explicitly() {
        assert!(matches!(
            load_pipeline("  "),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            StanzaTokenizer::new(
                Arc::new(Vocab::new()),
                StanzaOptions::new("en")
                    .with_dir("/nonexistent/stanza/resources")
                    .with_download_method(StanzaDownloadMethod::None),
            ),
            Err(SpacyError::InvalidInput(_))
        ));

        let mut hub = RegistryHub::new();
        register_stanza_registries(&mut hub).unwrap();
        let langs = builtin_language_registry().unwrap();
        let factories = builtin_factory_registry().unwrap();

        let missing_lang_cfg = Config::from_str(
            "[nlp]\nlang = \"en\"\npipeline = []\n\n[nlp.tokenizer]\n@tokenizers = \"spacy_stanza.PipelineAsTokenizer.v1\"\n",
        )
        .unwrap();
        let missing_err = Language::from_config_with_options(
            &missing_lang_cfg,
            FromConfigOptions {
                lang_registry: Some(&langs),
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(missing_err, SpacyError::Config(_)));
        assert!(!missing_err.to_string().contains("DD:"));
    }
}
