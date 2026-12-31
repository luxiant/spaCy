# Clean-Room Community Pipeline Recipes

> **Scope:** Declarative training configurations, dataset provenance manifests, and reproducible GPU training scripts for the clean-room community pipelines distributed for `spacy-resf`.
> **Audience:** Contributors and auditors reproducing or verifying clean-room multilingual model weights.

This directory stores lightweight text recipes only. Raw training corpora, intermediate `.spacy` `DocBin` files, and trained model binaries are excluded from version control and from the published `spacy-resf-community-pipeline` crate archive.

## Target Clean-Room Pipelines

Each subdirectory defines a CPU-compatible spaCy `3.8` small (`sm`) pipeline trained from attributed Universal Dependencies (`r2.19`) treebanks and open named-entity corpora.

| Language | Pipeline ID | Components | Tokenizer Backend | Granularity | Upstream Corpus and License | Commercial Use |
| --- | --- | --- | --- | --- | --- | --- |
| Arabic (`ar`) | `ar_dep_news_sm-1.0.0` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | `morpheme_segmentation.SegmenterTokenizer.v1` (Archetype B) | `clitic_split` | `UD_Arabic-PADT` `r2.19` (`CC-BY-NC-SA-3.0`) | No |
| Hungarian (`hu`) | `hu_dep_news_sm-1.0.0` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | `morpheme_segmentation.SegmenterTokenizer.v1` (Archetype B) | `word_with_morph` | `UD_Hungarian-Szeged` `r2.19` (`CC-BY-NC-SA-3.0`) | No |
| Indonesian (`id`) | `id_dep_news_sm-1.0.0` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | `morpheme_segmentation.SegmenterTokenizer.v1` (Archetype B) | `clitic_split` | `UD_Indonesian-GSD` `r2.19` (`CC-BY-SA-4.0`) | Yes |
| Latin (`la`) | `la_dep_news_sm-1.0.0` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | `spacy.Tokenizer.v1` (Archetype A rule pack) | None | `UD_Latin-LLCT` `r2.19` (`CC-BY-SA-4.0`) | Yes |
| Slovak (`sk`) | `sk_dep_news_sm-1.0.0` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | `spacy.Tokenizer.v1` (Archetype A rule pack) | None | `UD_Slovak-SNK` `r2.19` (`CC-BY-SA-4.0`) | Yes |
| Thai (`th`) | `th_core_news_sm-1.0.0` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | `morpheme_segmentation.SegmenterTokenizer.v1` (Archetype C) | `word_with_morph` | `UD_Thai-TUD` `r2.19` (`CC-BY-SA-4.0`) + `ThaiNER` `1.3` (`CC-BY-3.0`) | Yes |
| Urdu (`ur`) | `ur_dep_news_sm-1.0.0` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | `morpheme_segmentation.SegmenterTokenizer.v1` (Archetype B) | `word_with_morph` | `UD_Urdu-UDTB` `r2.19` (`CC-BY-NC-SA-4.0`) | No |
| Vietnamese (`vi`) | `vi_dep_news_sm-1.0.0` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | `morpheme_segmentation.SegmenterTokenizer.v1` (Archetype C) | `word_with_morph` | `UD_Vietnamese-VTB` `r2.19` (`CC-BY-SA-4.0`) | Yes |

### Named Entity Recognition (`ner`) Scope and Downstream Alternatives

Among the eight clean-room recipes, only `th_core_news_sm-1.0.0` includes a statistical `ner` component (trained on `ThaiNER` `1.3` alongside `UD_Thai-TUD` `r2.19`). The remaining seven recipes (`ar`, `hu`, `id`, `la`, `sk`, `ur`, `vi`) produce syntax-only `*_dep_news_sm` pipelines (`tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`) without `ner`: Universal Dependencies treebanks do not annotate named-entity spans, and candidate third-party entity datasets for those languages were excluded where SPDX licensing terms could not be verified or where automatically projected silver-standard spans conflicted with news/prose domain boundaries.

When named-entity extraction is required alongside one of the seven `*_dep_news_sm` pipelines, attach a rule- or lexicon-based `EntityRuler` (`entity_ruler` in `spacy-resf-rules`) or append a structured `spacy-resf-llm` NER component (`spacy.NER.v1` / `spacy.NER.v2` / `spacy.NER.v3`).

## Directory Layout

```text
community-models/recipes/
├── README.md
├── colab_train.ipynb
├── scripts/
│   ├── pretokenized_tokenizer.py
│   └── train_colab.py
└── <lang>/
    ├── config.cfg
    └── sources.json
```

- `<lang>/sources.json`: Records the exact repository URL, Git tag and commit SHA, SPDX license identifier, commercial usability flag, split sentence counts, and required `spacy-resf-community-pipeline` Cargo features.
- `<lang>/config.cfg`: Declares a CPU-compatible neural architecture (`spacy.Tok2Vec.v2`, `spacy.MultiHashEmbed.v2`, `spacy.MaxoutWindowEncoder.v2`, `spacy.Tagger.v2`, and `spacy.TransitionBasedParser.v2`) together with the canonical `[nlp.tokenizer]` block loaded at runtime by `spacy-resf`. For `th_core_news_sm`, `ner` owns an independent `spacy.Tok2Vec.v2` encoder so disjoint syntax (`UD_Thai-TUD`) and entity (`ThaiNER`) annotations train without gradient interference. For `vi_dep_news_sm`, `[components.tagger]` sets `neg_prefix = "!__NEG__"` to prevent collision between the `"!"` XPOS punctuation tag in `UD_Vietnamese-VTB` and spaCy's default `"!"` negation prefix.
- `colab_train.ipynb`: Reproducible Google Colab GPU training notebook; skips redundant `spacy[cuda12x]` installation when a GPU-enabled `spacy 3.8.*` runtime (`spacy.prefer_gpu() == True`) is already active.
- `scripts/pretokenized_tokenizer.py`: Registers a lookup-backed Python spaCy `3.8` tokenizer that replays exact `morpheme_segmentation` v1.1.0 token boundaries from pre-extracted `tokens_*.jsonl` tables during GPU training.
- `scripts/train_colab.py`: Builds `.spacy` `DocBin` corpora, executes `spacy train` and `spacy evaluate`, restores the canonical `[nlp.tokenizer]` block, populates `morphologizer/cfg` `"labels"` and `meta.json` provenance fields, and bundles `cleanroom_trained.tar.gz`.

## Reproducing Training on a GPU Host or Google Colab

1. Clone the upstream datasets at the exact commits recorded in `<lang>/sources.json` into an external temporary directory outside this repository.
2. Extract token boundaries (`tokens_{train,dev,test}.jsonl`) and surface-aligned gold records (`gold_{train,dev,test}.jsonl`) using `spacy-resf-community-pipeline` (`--features all-community-languages,bundled-dicts`) so Python training and Rust inference share identical segmentation boundaries.
3. Upload the prepared bundle to a GPU host with `spacy>=3.8.0,<3.9.0` installed (or open `colab_train.ipynb` in Google Colab) and run:

```bash
python3 recipes/scripts/train_colab.py \
    --bundle-dir /path/to/lang_archive_colab_bundle \
    --output-dir /path/to/colab_output \
    --langs all \
    --gpu-id 0
```

4. Package each finalized `cleanroom_trained/<lang>/model-best` directory into a deterministic `.tar.gz` archive with `spacy-resf package --build sdist` and verify loading with `spacy_community_pipeline::load_community_model`.
