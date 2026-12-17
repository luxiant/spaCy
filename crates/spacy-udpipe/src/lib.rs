//! Independent MIT UDPipe [`spacy_language::tokenizer::DocTokenizer`] adapter
//! crate for `spacy-resf`.
//!
//! Wraps the pure-Rust `udpipe-resf` inference engine behind opaque types
//! ([`UDPipeTokenizer`], [`UDPipeOptions`]) and
//! [`spacy_infra::error::SpacyError`], keeping all external engine types and
//! errors private while providing an offline Universal Dependencies CoNLL-U
//! conversion path ([`conllu_to_doc`]).
//!
//! # Quick Start
//!
//! ## Offline CoNLL-U Conversion
//!
//! ```rust
//! use std::sync::Arc;
//! use spacy_core::Vocab;
//! use spacy_udpipe::conllu_to_doc;
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let conllu = concat!(
//!     "# text = Cats sleep.\n",
//!     "1\tCats\tcat\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n",
//!     "2\tsleep\tsleep\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No\n",
//!     "3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n",
//! );
//! let doc = conllu_to_doc(Arc::new(Vocab::new()), conllu)?;
//! assert_eq!(doc.text(), "Cats sleep.");
//! assert_eq!(doc.len(), 3);
//! # Ok(())
//! # }
//! ```
//!
//! ## Loading a Local UDPipe Model File
//!
//! ```rust,no_run
//! use spacy_udpipe::{UDPipeOptions, load_from_path_with_options};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let options = UDPipeOptions::new().with_tag(true).with_parse(true);
//! let nlp = load_from_path_with_options("en", "models/english-ewt.udpipe2", options)?;
//! let doc = nlp.call("Cats sleep.")?;
//! assert_eq!(doc.len(), 3);
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

// DD:DQ-240 — Isolate crates/spacy-udpipe with unidirectional core dependencies and default inference-only udpipe-resf features.
// DD:DQ-370 — Bundle root MIT LICENSE in this independent satellite crate archive via include "/LICENSE".
// DD:DQ-241 — Wrap udpipe-resf behind opaque UDPipeTokenizer (DocTokenizer + Send + Sync), UDPipeOptions, and SpacyError.
// DD:DQ-242 — Map UD sentences to spacy::Doc preserving SpaceAfter=No, MWT rules, sent_start-before-DEP ordering, and offline conllu_to_doc.
// DD:DQ-243 — Provide load_from_path* helpers, explicit register_udpipe_registries, and strict local model_path validation.

mod error;
mod mapping;
mod options;
mod registry;
mod tokenizer;

pub use mapping::{MAX_CONLLU_INPUT_BYTES, conllu_to_doc};
pub use options::UDPipeOptions;
pub use registry::{
    UDPIPE_TOKENIZER_FACTORY, attach_conllu_tokenizer, load_from_path, load_from_path_with_options,
    register_udpipe_registries,
};
pub use tokenizer::UDPipeTokenizer;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use spacy_core::parts_of_speech::Pos;
    use spacy_core::vocab::Vocab;
    use spacy_infra::config::Config;
    use spacy_infra::error::SpacyError;
    use spacy_infra::registry::RegistryHub;
    use spacy_language::language::{FromConfigOptions, Language};
    use spacy_language::tokenizer::DocTokenizer;
    use spacy_rules::{builtin_factory_registry, builtin_language_registry};
    use udpipe_resf::infra::container::{
        MultiwordSplitterSection, TokenizerSection, UdpipeContainer,
    };
    use udpipe_resf::{GruTokenizer, GruTokenizerParams, MultiwordSplitter};

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    fn build_synthetic_udpipe_tokenizer_bytes() -> Vec<u8> {
        let mut params = GruTokenizerParams::new(2, 2, 50, false, 16).unwrap();
        for j in 0..16 {
            params.gru_fwd.x_z.bias[j] = -10.0;
            params.gru_fwd.x.weights[j * 16 + j] = 2.0;
        }
        params.projection_fwd.bias = vec![1.0, 0.0, 0.0];
        params.projection_fwd.weights[16] = 5.0;
        params.projection_fwd.weights[32 + 1] = 5.0;
        let mut e_eot = vec![0.0_f32; 16];
        e_eot[0] = 1.0;
        params.embeddings.insert('l', e_eot);
        let mut e_eos = vec![0.0_f32; 16];
        e_eos[1] = 1.0;
        params.embeddings.insert('.', e_eos);
        let gru = GruTokenizer::from_params(params).unwrap();
        let tok_section = TokenizerSection::Gru {
            version: 2,
            payload: gru.to_payload_bytes().unwrap(),
        };

        let mut full = BTreeMap::new();
        full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
        let splitter = MultiwordSplitter::new(2, full, BTreeMap::new()).unwrap();
        let mwt_section =
            MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap();

        let container =
            UdpipeContainer::new_tokenizer_only(3, Some(tok_section), Some(mwt_section)).unwrap();
        container.to_tokenizer_only_bytes().unwrap()
    }

    #[test]
    fn types_are_send_and_sync_and_non_serializable() {
        assert_send_sync::<UDPipeOptions>();
        assert_send_sync::<UDPipeTokenizer>();

        let vocab = Arc::new(Vocab::new());
        let tok = UDPipeTokenizer::from_conllu_processor(vocab, UDPipeOptions::new(), |_| {
            Ok(String::new())
        });
        assert!(!tok.is_serializable());
        assert!(matches!(
            tok.explain("hello"),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            tok.to_bytes(&[]),
            Err(SpacyError::Serialization { .. })
        ));
    }

    #[test]
    fn conllu_to_doc_maps_space_after_mwt_custom_upos_and_multi_sentence_parse() {
        let vocab = Arc::new(Vocab::new());
        let conllu = concat!(
            "# sent_id = 1\n",
            "1\tVoy\tir\tVERB\tVMIP1S0\tMood=Ind|Number=Sing|Person=1\t0\troot\t_\t_\n",
            "2-3\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n",
            "2\tde\tde\tADP\tSPS00\t_\t4\tcase\t_\t_\n",
            "3\tel\tel\tDET\tDA0MS0\tDefinite=Def|Gender=Masc\t4\tdet\t_\t_\n",
            "4\tparque\tparque\tCUSTOM_TAG\tNCMS000\tGender=Masc|Number=Sing\t1\tobl\t_\tSpaceAfter=No\n",
            "5\t.\t.\tPUNCT\tFp\t_\t1\tpunct\t_\t_\n",
            "\n",
            "# sent_id = 2\n",
            "1\tElla\tél\tPRON\tPP3FS000\tNumber=Sing|Person=3\t2\tnsubj\t_\t_\n",
            "2\tsaltó\tsaltar\tVERB\tVMIS3S0\tTense=Past\t0\troot\t_\tSpaceAfter=No\n",
            "3\t!\t!\tPUNCT\tFat\t_\t2\tpunct\t_\t_\n",
            "\n",
        );

        let doc = conllu_to_doc(Arc::clone(&vocab), conllu).unwrap();
        assert_eq!(doc.len(), 8);
        assert_eq!(doc.text(), "Voy deel parque. Ella saltó!");

        // Sentence boundaries and MWT spacing
        let sents = doc.sents().unwrap();
        assert_eq!(sents.len(), 2);
        assert_eq!(sents[0].start(), 0);
        assert_eq!(sents[0].end(), 5);
        assert_eq!(sents[1].start(), 5);
        assert_eq!(sents[1].end(), 8);

        assert_eq!(doc.get(1).unwrap().text(), "de");
        assert_eq!(doc.get(1).unwrap().whitespace_(), "");
        assert_eq!(doc.get(2).unwrap().text(), "el");
        assert_eq!(doc.get(2).unwrap().whitespace_(), " ");
        assert_eq!(doc.get(3).unwrap().text(), "parque");
        assert_eq!(doc.get(3).unwrap().whitespace_(), "");
        assert_eq!(doc.get(4).unwrap().text(), ".");
        assert_eq!(doc.get(4).unwrap().whitespace_(), " ");

        // Non-standard UPOS normalizes safely to Pos::X while preserving XPOS/lemma/morph.
        let parque = doc.get(3).unwrap();
        assert_eq!(parque.pos(), Pos::X);
        assert_eq!(parque.tag_().unwrap().as_ref(), "NCMS000");
        assert_eq!(parque.lemma_().unwrap().as_ref(), "parque");
        let morph_text = parque.morph().unwrap().to_string();
        assert!(morph_text.contains("Gender=Masc"));
        assert!(morph_text.contains("Number=Sing"));

        // Syntactic head offsets across both sentences.
        assert_eq!(doc.get(0).unwrap().head().i(), 0);
        assert_eq!(doc.get(0).unwrap().dep_().unwrap().as_ref(), "root");
        assert_eq!(doc.get(1).unwrap().head().i(), 3);
        assert_eq!(doc.get(1).unwrap().dep_().unwrap().as_ref(), "case");
        assert_eq!(doc.get(3).unwrap().head().i(), 0);
        assert_eq!(doc.get(5).unwrap().head().i(), 6);
        assert_eq!(doc.get(5).unwrap().dep_().unwrap().as_ref(), "nsubj");
        assert_eq!(doc.get(6).unwrap().head().i(), 6);
        assert_eq!(doc.get(6).unwrap().dep_().unwrap().as_ref(), "root");
        assert_eq!(doc.get(7).unwrap().head().i(), 6);

        // Empty and whitespace-only inputs yield zero-token Doc.
        let empty_doc = conllu_to_doc(Arc::clone(&vocab), "   \n\t  ").unwrap();
        assert_eq!(empty_doc.len(), 0);
        assert_eq!(empty_doc.text(), "");
    }

    #[test]
    fn conllu_to_doc_rejects_malformed_rows_and_out_of_bounds_head() {
        let vocab = Arc::new(Vocab::new());

        let bad_cols = "1\tHello\thello\n";
        let err_cols = conllu_to_doc(Arc::clone(&vocab), bad_cols).unwrap_err();
        assert!(matches!(err_cols, SpacyError::InvalidInput(_)));
        assert!(!err_cols.to_string().contains("DD:"));

        let bad_head = "1\tHello\thello\tINTJ\tUH\t_\t99\troot\t_\t_\n\n";
        let err_head = conllu_to_doc(Arc::clone(&vocab), bad_head).unwrap_err();
        assert!(matches!(err_head, SpacyError::InvalidInput(_)));
        assert!(!err_head.to_string().contains("DD:"));
    }

    #[test]
    fn synthetic_udpipe_model_supports_direct_inference_and_registry_errors() {
        let vocab = Arc::new(Vocab::new());
        let bytes = build_synthetic_udpipe_tokenizer_bytes();
        let opts = UDPipeOptions::new().with_tag(false).with_parse(false);
        let tok = UDPipeTokenizer::from_bytes(Arc::clone(&vocab), &bytes, opts).unwrap();

        let empty = tok.tokenize("   ").unwrap();
        assert_eq!(empty.len(), 0);

        let doc = tok.tokenize("del .").unwrap();
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.get(0).unwrap().text(), "de");
        assert_eq!(doc.get(0).unwrap().whitespace_(), "");
        assert_eq!(doc.get(1).unwrap().text(), "el");
        assert_eq!(doc.get(2).unwrap().text(), ".");

        // Registry validation: missing model_path and missing file must fail explicitly.
        let mut hub = RegistryHub::new();
        register_udpipe_registries(&mut hub).unwrap();
        let langs = builtin_language_registry().unwrap();
        let factories = builtin_factory_registry().unwrap();

        let missing_path_cfg = Config::from_str(
            "[nlp]\nlang = \"en\"\npipeline = []\n\n[nlp.tokenizer]\n@tokenizers = \"spacy_udpipe.PipelineAsTokenizer.v1\"\n",
        )
        .unwrap();
        let missing_err = Language::from_config_with_options(
            &missing_path_cfg,
            FromConfigOptions {
                lang_registry: Some(&langs),
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(missing_err, SpacyError::Config(_)));

        let nonexistent_cfg = Config::from_str(
            "[nlp]\nlang = \"en\"\npipeline = []\n\n[nlp.tokenizer]\n@tokenizers = \"spacy_udpipe.PipelineAsTokenizer.v1\"\nmodel_path = \"/nonexistent/path/model.udpipe\"\n",
        )
        .unwrap();
        let io_err = Language::from_config_with_options(
            &nonexistent_cfg,
            FromConfigOptions {
                lang_registry: Some(&langs),
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(io_err, SpacyError::Io(_)));
        assert!(!io_err.to_string().contains("DD:"));
    }
}
