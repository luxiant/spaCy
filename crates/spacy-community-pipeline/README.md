# spacy-resf-community-pipeline

Independent MIT-licensed satellite crate providing the community multilingual model metadata registry, pure safe Rust FIPS 180-4 SHA-256 integrity verifier, and optional [`morpheme_segmentation`](https://crates.io/crates/morpheme_segmentation) tokenizer integration for [`spacy-resf`](https://github.com/luxiant/spacy) pipelines.

The default configuration (`default = []`) compiles only pure MIT-licensed metadata validation, filtering, and SHA-256 hashing modules without pulling in external segmentation engines or embedded dictionaries. Optional feature flags activate individual language rule packs and morphological segmenters on demand while isolating all `morpheme_segmentation` types behind `SpacyError` and standard `spacy-resf` registries.

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Yes | Pure MIT metadata index (`CommunityRegistry`), `RegistryFilter`, and streaming FIPS 180-4 SHA-256 verifier |
| `segmenter` | No | Enables the `morpheme_segmentation` bridge (`"morpheme_segmentation.SegmenterTokenizer.v1"`) |
| `bundled-dicts` | No | Enables `segmenter` and embeds attributed core lexicons for dictionary-backed languages |
| `lang-bg`, `lang-cs`, `lang-sk`, `lang-la` | No | Archetype A native rule-pack language specifications |
| `lang-hu`, `lang-tr`, `lang-fa`, `lang-tl`, `lang-id`, `lang-ar`, `lang-ur` | No | Archetype B affix, clitic, and morphotactic segmenters (pair with `bundled-dicts` for embedded lexicons) |
| `lang-th`, `lang-vi` | No | Archetype C dictionary-graph segmenters (pair with `bundled-dicts` for embedded lexicons) |
| `community-mirrored` | No | Convenience bundle for nine community language features (`bg`, `cs`, `sk`, `la`, `hu`, `tr`, `fa`, `tl`, `id`) |
| `community-cleanroom` | No | Convenience bundle for four community language features (`th`, `vi`, `ar`, `ur`) |
| `all-community-languages` | No | Enables both `community-mirrored` and `community-cleanroom` (all 13 community target languages) |
| `all-segmenter-languages` | No | Enables all 60 active language codes and `bundled-dicts` from `morpheme_segmentation` |

## Registered Community Catalog (14 Models, 13 Languages)

The canonical `community-models/registry.json` index (mirrored byte-for-byte in `src/bundled_registry.json`) lists 14 pure-Rust-compatible CPU pipeline archives hosted under the `community-models-v1` release tag: 6 repackaged upstream releases (`mirrored`) and 8 clean-room Universal Dependencies `r2.19` pipelines (`cleanroom`).

| Language | Model ID | Origin | Pipeline Components | Includes NER | Tokenizer Backend (`granularity`) | SPDX License | Commercial Use |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Arabic (`ar`) | `ar_dep_news_sm-1.0.0` | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | No | `morpheme_segmenter` (`clitic_split`) | `CC-BY-NC-SA-3.0` | No |
| Bulgarian (`bg`) | `bg_news_lg-3.8.0` | `mirrored` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | Yes | `native_rule_pack` (`null`) | `CC-BY-NC-SA-3.0` | No |
| Czech (`cs`) | `cs_core_news_sm-0.2.1` | `mirrored` | `tok2vec`, `morphologizer`, `parser`, `trainable_lemmatizer`, `ner` | Yes | `native_rule_pack` (`null`) | `CC-BY-NC-SA-3.0` | No |
| Persian (`fa`) | `fa_core_news_md-3.8.0` | `mirrored` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | Yes | `morpheme_segmenter` (`word_with_morph`) | `CC-BY-SA-4.0` | Yes |
| Persian (`fa`) | `fa_core_news_sm-3.8.0` | `mirrored` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | Yes | `morpheme_segmenter` (`word_with_morph`) | `CC-BY-SA-4.0` | Yes |
| Hungarian (`hu`) | `hu_dep_news_sm-1.0.0` | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | No | `morpheme_segmenter` (`word_with_morph`) | `CC-BY-NC-SA-3.0` | No |
| Indonesian (`id`) | `id_dep_news_sm-1.0.0` | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | No | `morpheme_segmenter` (`clitic_split`) | `CC-BY-SA-4.0` | Yes |
| Latin (`la`) | `la_dep_news_sm-1.0.0` | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | No | `native_rule_pack` (`null`) | `CC-BY-SA-4.0` | Yes |
| Slovak (`sk`) | `sk_dep_news_sm-1.0.0` | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | No | `native_rule_pack` (`null`) | `CC-BY-SA-4.0` | Yes |
| Thai (`th`) | `th_core_news_sm-1.0.0` | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | Yes | `morpheme_segmenter` (`word_with_morph`) | `CC-BY-SA-4.0 AND CC-BY-3.0` | Yes |
| Tagalog (`tl`) | `tl_calamancy_md-0.2.0` | `mirrored` | `tok2vec`, `trainable_lemmatizer`, `tagger`, `morphologizer`, `parser`, `ner` | Yes | `morpheme_segmenter` (`word_with_morph`) | `MIT AND GPL-3.0-only AND CC-BY-NC-SA-4.0` | No |
| Turkish (`tr`) | `tr_core_news_md-3.4.2` | `mirrored` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | Yes | `morpheme_segmenter` (`word_with_morph`) | `CC-BY-SA-4.0` | Yes |
| Urdu (`ur`) | `ur_dep_news_sm-1.0.0` | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | No | `morpheme_segmenter` (`word_with_morph`) | `CC-BY-NC-SA-4.0` | No |
| Vietnamese (`vi`) | `vi_dep_news_sm-1.0.0` | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | No | `morpheme_segmenter` (`word_with_morph`) | `CC-BY-SA-4.0` | Yes |

### Syntax-Only Clean-Room Models (No NER) and Entity Alternatives

Seven archives in the catalog include a statistical `ner` component: the six mirrored pipelines (`bg_news_lg`, `cs_core_news_sm`, `fa_core_news_md`, `fa_core_news_sm`, `tl_calamancy_md`, `tr_core_news_md`) and `th_core_news_sm` (trained jointly on `UD_Thai-TUD` `r2.19` and `ThaiNER` `1.3`).

The remaining seven clean-room pipelines (`ar_dep_news_sm`, `hu_dep_news_sm`, `id_dep_news_sm`, `la_dep_news_sm`, `sk_dep_news_sm`, `ur_dep_news_sm`, and `vi_dep_news_sm`) are syntax-only packages (`*_dep_news_sm`) and omit an `ner` component. Universal Dependencies treebanks do not annotate named-entity spans, and candidate third-party entity corpora for those languages were excluded where licensing terms were unverifiable or where automatically projected silver-standard spans introduced severe domain and boundary mismatch.

To list only community pipelines that include `ner`:

```bash
spacy-resf download --community --list --component ner
```

For named-entity extraction in languages served by syntax-only `*_dep_news_sm` packages, attach a pattern- or lexicon-driven `EntityRuler` (`entity_ruler` in `spacy-resf-rules`) after the syntactic components, or append a structured `spacy-resf-llm` NER task (`spacy.NER.v1` / `spacy.NER.v2` / `spacy.NER.v3`).

## Usage

```toml
[dependencies]
spacy-resf-community-pipeline = "1.0"
```

### Inspect and Filter the Community Model Registry

```rust
use spacy_community_pipeline::{CommunityRegistry, ModelOrigin, RegistryFilter};

fn main() -> spacy_infra::error::Result<()> {
    let registry = CommunityRegistry::bundled_snapshot()?;
    let filter = RegistryFilter::new()
        .with_origin(ModelOrigin::Cleanroom)
        .with_commercial_only(true);
    let matches = registry.filter(&filter);
    assert_eq!(matches.len(), 5);
    Ok(())
}
```

### Load a Community Language Pipeline (with Feature Flags)

```toml
[dependencies]
spacy-resf-community-pipeline = { version = "1.0", features = ["lang-hu", "bundled-dicts"] }
```

```rust,ignore
use spacy_community_pipeline::{blank_community, load_community_model};

fn main() -> spacy_infra::error::Result<()> {
    let blank_hu = blank_community("hu")?;
    let doc = blank_hu.call("Tudod-e, hogy a víz 100°C-ben forr?")?;
    assert_eq!(doc.text(), "Tudod-e, hogy a víz 100°C-ben forr?");

    let nlp = load_community_model("hu_dep_news_sm")?;
    let _annotated = nlp.call("Budapest Magyarország fővárosa.")?;
    Ok(())
}
```

## Optional Real-Model Verification

The `real_models_smoke` test target validates locally installed archives across all 14 registered models as well as live HTTPS download, streaming SHA-256 verification, extraction, and loading from `community-models-v1`:

```bash
# Verify all 14 locally unpacked community archives under SPACY_COMMUNITY_MODEL_DIR
SPACY_COMMUNITY_MODEL_DIR=/path/to/installed_community_models \
  cargo test -p spacy-resf-community-pipeline --test real_models_smoke \
  tier2_local_installed_community_models_smoke \
  --features all-community-languages,bundled-dicts -- --ignored --nocapture

# Verify live remote registry lookup, streaming SHA-256 check, extraction, and model load
SPACY_LIVE_COMMUNITY_TEST=1 \
  cargo test -p spacy-resf-community-pipeline --test real_models_smoke \
  tier3_live_community_registry_and_download_smoke \
  --features all-community-languages,bundled-dicts -- --ignored --nocapture
```

## License and Attribution

- This crate (`spacy-resf-community-pipeline`) is licensed under the **MIT License**. See [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE).
- With default features (`default = []`), no non-MIT code or dictionary data is compiled or linked.
- Enabling `segmenter` or any `lang-*` / `all-*-languages` feature links [`morpheme_segmentation`](https://crates.io/crates/morpheme_segmentation) (`1.1.0`), whose Rust source code is licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**:
  - Repository: <https://github.com/luxiant/morpheme_segmentation>
  - Crate registry: <https://crates.io/crates/morpheme_segmentation>
- Enabling `bundled-dicts` (or `all-segmenter-languages`) embeds compressed lexical tables from `morpheme_segmentation` under their respective upstream data licenses (`Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0`, including `MIT` for Indonesian/Persian, `Apache-2.0` for Turkish, `CC0-1.0` for Thai, `CC-BY-4.0` for Arabic, `CC-BY-SA-4.0` for Hungarian/Tagalog/Vietnamese, and composite `MIT` plus `CC-BY-SA-4.0` for Urdu; see the upstream `NOTICE` file in `morpheme_segmentation` for per-resource attribution).
- Downloadable community pipeline archives listed in `community-models/registry.json` are governed by their upstream model or corpus SPDX licenses rather than the MIT license of this crate: `CC-BY-SA-4.0` (`fa_core_news_sm`, `fa_core_news_md`, `id_dep_news_sm`, `la_dep_news_sm`, `sk_dep_news_sm`, `tr_core_news_md`, `vi_dep_news_sm`), `CC-BY-SA-4.0 AND CC-BY-3.0` (`th_core_news_sm`), `CC-BY-NC-SA-3.0` (`ar_dep_news_sm`, `bg_news_lg`, `cs_core_news_sm`, `hu_dep_news_sm` — non-commercial `commercial_use: false`), `CC-BY-NC-SA-4.0` (`ur_dep_news_sm` — non-commercial `commercial_use: false`), and `MIT AND GPL-3.0-only AND CC-BY-NC-SA-4.0` (`tl_calamancy_md` — non-commercial `commercial_use: false`). `spacy-resf download --community` pre-verifies SHA-256 digests and prints upstream provenance, license terms, and non-commercial warnings during installation.
