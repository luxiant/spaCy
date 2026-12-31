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
| `community-mirrored` | No | Convenience bundle for mirrored community languages (`bg`, `cs`, `sk`, `la`, `hu`, `tr`, `fa`, `tl`, `id`) |
| `community-cleanroom` | No | Convenience bundle for clean-room community languages (`th`, `vi`, `ar`, `ur`) |
| `all-community-languages` | No | Enables both `community-mirrored` and `community-cleanroom` (all 13 community target languages) |
| `all-segmenter-languages` | No | Enables all 60 active language codes and `bundled-dicts` from `morpheme_segmentation` |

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
    assert!(matches.len() <= registry.models().len());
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

    let nlp = load_community_model("hu_core_news_md")?;
    let _annotated = nlp.call("Budapest Magyarország fővárosa.")?;
    Ok(())
}
```

## License and Attribution

- This crate (`spacy-resf-community-pipeline`) is licensed under the **MIT License**. See [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE).
- With default features (`default = []`), no non-MIT code or dictionary data is compiled or linked.
- Enabling `segmenter` or any `lang-*` / `all-*-languages` feature links [`morpheme_segmentation`](https://crates.io/crates/morpheme_segmentation) (`1.1.0`), whose Rust source code is licensed under the **Apache License, Version 2.0 (Apache-2.0)**:
  - Repository: <https://github.com/luxiant/morpheme_segmentation>
  - Crate registry: <https://crates.io/crates/morpheme_segmentation>
- Enabling `bundled-dicts` (or `all-segmenter-languages`) embeds compressed lexical tables from `morpheme_segmentation` under their respective upstream data licenses (`Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0`, including `MIT` for Indonesian/Persian, `Apache-2.0` for Turkish, `CC0-1.0` for Thai, `CC-BY-4.0` for Arabic, `CC-BY-SA-4.0` for Hungarian/Tagalog/Vietnamese, and composite `MIT` plus `CC-BY-SA-4.0` for Urdu; see the upstream `NOTICE` file in `morpheme_segmentation` for per-resource attribution).
- Individual downloadable community pipeline archives listed in `community-models/registry.json` carry their own model weight licenses and commercial-use flags (`license`, `commercial_use`, and `provenance`), which are validated and displayed during installation.
