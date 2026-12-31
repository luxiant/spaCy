"""Build DocBin corpora, run spaCy 3.8 GPU training, evaluate on held-out test sets, and finalize artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALL_CLEANROOM_LANGS: Tuple[str, ...] = ("ar", "hu", "id", "la", "sk", "th", "ur", "vi")


def _build_docs_from_gold_jsonl(jsonl_path: Path, vocab) -> Tuple[List[Any], List[Any], List[Any]]:
    """Construct all, syntax-only, and ner-only spaCy Docs from pre-aligned gold JSONL records."""
    from spacy.tokens import Doc
    from spacy.util import filter_spans

    all_docs: List[Any] = []
    syntax_docs: List[Any] = []
    ner_docs: List[Any] = []

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            kind = rec["kind"]
            words: List[str] = rec["words"]
            spaces: List[bool] = rec["spaces"]
            doc = Doc(vocab, words=words, spaces=spaces)
            if doc.text != rec["text"]:
                raise ValueError(
                    f"{jsonl_path}:{line_no}: reconstructed Doc.text mismatch "
                    f"({len(doc.text)} vs {len(rec['text'])} chars)"
                )

            n_tokens = len(doc)
            if kind == "syntax":
                pos_list: List[str] = rec["pos"]
                tag_list: List[str] = rec["tags"]
                morph_list: List[str] = rec["morphs"]
                lemma_list: List[str] = rec["lemmas"]
                head_list: List[int] = rec["heads"]
                dep_list: List[str] = rec["deps"]
                sent_starts: List[bool] = rec["sent_starts"]

                for field_name, seq in (
                    ("pos", pos_list),
                    ("tags", tag_list),
                    ("morphs", morph_list),
                    ("lemmas", lemma_list),
                    ("heads", head_list),
                    ("deps", dep_list),
                    ("sent_starts", sent_starts),
                ):
                    if len(seq) != n_tokens:
                        raise ValueError(
                            f"{jsonl_path}:{line_no}: '{field_name}' length {len(seq)} "
                            f"does not match token count {n_tokens}"
                        )

                # 1. Assign sentence starts first while doc.has_annotation("DEP") is False (avoids [E043]).
                for idx, token in enumerate(doc):
                    token.is_sent_start = bool(sent_starts[idx])

                # 2. Assign lexical/morphological attributes; keep ENT_IOB unset (0) on syntax-only records.
                for idx, token in enumerate(doc):
                    if pos_list[idx]:
                        token.pos_ = pos_list[idx]
                    if tag_list[idx]:
                        token.tag_ = tag_list[idx]
                    if morph_list[idx]:
                        token.set_morph(morph_list[idx])
                    else:
                        token.set_morph(None)
                    if lemma_list[idx]:
                        token.lemma_ = lemma_list[idx]

                # 3. Assign dep_ across all tokens before head so set_children_from_heads sees non-missing roots.
                for idx, token in enumerate(doc):
                    token.dep_ = dep_list[idx] or "dep"
                for idx, token in enumerate(doc):
                    token.head = doc[int(head_list[idx])]

                all_docs.append(doc)
                syntax_docs.append(doc)
            elif kind == "ner":
                sent_starts = rec.get("sent_starts")
                if sent_starts is not None and len(sent_starts) != n_tokens:
                    raise ValueError(
                        f"{jsonl_path}:{line_no}: 'sent_starts' length {len(sent_starts)} "
                        f"does not match token count {n_tokens}"
                    )
                for idx, token in enumerate(doc):
                    if sent_starts is not None:
                        token.is_sent_start = bool(sent_starts[idx])
                    else:
                        token.is_sent_start = idx == 0

                spans = []
                for start_char, end_char, label in rec["ents"]:
                    span = doc.char_span(
                        int(start_char),
                        int(end_char),
                        label=str(label),
                        alignment_mode="contract",
                    )
                    if span is None:
                        span = doc.char_span(
                            int(start_char),
                            int(end_char),
                            label=str(label),
                            alignment_mode="expand",
                        )
                    if span is not None and len(span) > 0 and not span.text.isspace():
                        spans.append(span)
                doc.set_ents(filter_spans(spans))
                all_docs.append(doc)
                ner_docs.append(doc)
            else:
                raise ValueError(f"{jsonl_path}:{line_no}: unknown record kind '{kind}'")

    return all_docs, syntax_docs, ner_docs


def _write_docbin(docs: Sequence[Any], out_path: Path) -> None:
    from spacy.tokens import DocBin

    out_path.parent.mkdir(parents=True, exist_ok=True)
    db = DocBin(store_user_data=False)
    for doc in docs:
        db.add(doc)
    db.to_disk(out_path)


def _extract_canonical_tokenizer_section(recipe_cfg_text: str) -> str:
    lines: List[str] = []
    in_tok = False
    for line in recipe_cfg_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_tok = stripped == "[nlp.tokenizer]" or stripped.startswith("[nlp.tokenizer.")
        if in_tok:
            lines.append(line)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines) + "\n"


def _restore_canonical_tokenizer_in_cfg(trained_cfg_path: Path, canonical_tok_block: str) -> None:
    raw = trained_cfg_path.read_text(encoding="utf-8")
    out_lines: List[str] = []
    cur_sec = ""
    skip_sec = False
    inserted = False

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if skip_sec and not inserted:
                out_lines.append(canonical_tok_block.rstrip("\n"))
                out_lines.append("")
                inserted = True
            cur_sec = stripped
            skip_sec = cur_sec == "[nlp.tokenizer]" or cur_sec.startswith("[nlp.tokenizer.")
        if skip_sec:
            continue
        if cur_sec == "[nlp]" and re.match(r"^tokenizer\s*=", stripped):
            continue
        out_lines.append(line)

    if not inserted:
        out_lines.append("")
        out_lines.append(canonical_tok_block.rstrip("\n"))

    trained_cfg_path.write_text("\n".join(out_lines).rstrip("\n") + "\n", encoding="utf-8")


def _finalize_model_best(
    model_best_dir: Path,
    recipe_cfg_path: Path,
    sources_meta: Dict[str, Any],
    eval_scores: Dict[str, Any],
) -> None:
    model_spec = sources_meta["model"]

    # 1. Restore canonical [nlp.tokenizer] block (and Archetype A rule-pack tokenizer file) for runtime loading.
    canonical_tok = _extract_canonical_tokenizer_section(
        recipe_cfg_path.read_text(encoding="utf-8")
    )
    _restore_canonical_tokenizer_in_cfg(model_best_dir / "config.cfg", canonical_tok)
    if model_spec["tokenizer_backend"]["archetype"] == "A":
        import spacy

        blank_nlp = spacy.blank(model_spec["lang"])
        blank_nlp.tokenizer.to_disk(model_best_dir / "tokenizer", exclude=["vocab"])

    # 2. Inject ordered "labels" list into morphologizer/cfg for spacy-resf Morphologizer compatibility.
    morph_cfg_path = model_best_dir / "morphologizer" / "cfg"
    if morph_cfg_path.is_file():
        mcfg = json.loads(morph_cfg_path.read_text(encoding="utf-8"))
        if "labels" not in mcfg and isinstance(mcfg.get("labels_morph"), dict):
            mcfg["labels"] = list(mcfg["labels_morph"].keys())
            morph_cfg_path.write_text(
                json.dumps(mcfg, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    # 3. Populate canonical meta.json fields and scalar evaluation metrics.
    meta_path = model_best_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    dataset_names = ", ".join(
        f"{d['name']} ({d['ref']})" for d in sources_meta.get("datasets", [])
    )

    meta["lang"] = model_spec["lang"]
    meta["name"] = model_spec["name"]
    meta["version"] = model_spec["version"]
    meta["spacy_version"] = model_spec["spacy_compat"]
    meta["license"] = model_spec["license"]
    meta["author"] = "spacy-resf contributors"
    meta["url"] = "https://github.com/luxiant/spacy"
    meta["description"] = (
        f"Clean-room {model_spec['lang']} CPU pipeline trained on {dataset_names} "
        f"for spacy-resf."
    )
    meta["pipeline"] = list(model_spec["pipeline"])
    meta["components"] = list(model_spec["pipeline"])
    meta["sources"] = [
        {
            "name": d["name"],
            "url": d["url"],
            "license": d["license"],
            "commit": d["commit"],
        }
        for d in sources_meta.get("datasets", [])
    ]

    if (
        isinstance(meta.get("vectors"), dict)
        and isinstance(meta["vectors"].get("keys"), int)
        and meta["vectors"]["keys"] < 0
    ):
        meta["vectors"]["keys"] = 0

    scalar_scores: Dict[str, float] = {}
    for key, val in eval_scores.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            scalar_scores[key] = round(float(val), 6)
    meta["performance"] = scalar_scores

    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _run_checked(cmd: List[str], env: Dict[str, str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def train_language(
    lang: str,
    bundle_dir: Path,
    output_dir: Path,
    gpu_id: int,
    max_steps: Optional[int],
) -> None:
    recipe_dir = bundle_dir / "recipes" / lang
    data_dir = bundle_dir / "data" / lang
    code_path = bundle_dir / "recipes" / "scripts" / "pretokenized_tokenizer.py"

    sources_path = recipe_dir / "sources.json"
    config_path = recipe_dir / "config.cfg"
    if not sources_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Missing recipe files for '{lang}' in '{recipe_dir}'")

    sources_meta = json.loads(sources_path.read_text(encoding="utf-8"))
    archetype = sources_meta["model"]["tokenizer_backend"]["archetype"]

    os.environ["SPACY_PRETOKENIZED_LOOKUP_DIR"] = str(data_dir.resolve())
    env = dict(os.environ)
    env["SPACY_PRETOKENIZED_LOOKUP_DIR"] = str(data_dir.resolve())

    work_dir = output_dir / "work" / lang
    corpus_dir = work_dir / "corpus"
    trained_dir = work_dir / "trained"
    shutil.rmtree(work_dir, ignore_errors=True)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    from spacy.vocab import Vocab

    vocab = Vocab()
    train_all, _, _ = _build_docs_from_gold_jsonl(data_dir / "gold_train.jsonl", vocab)
    dev_all, _, _ = _build_docs_from_gold_jsonl(data_dir / "gold_dev.jsonl", vocab)
    test_all, test_syn, test_ner = _build_docs_from_gold_jsonl(
        data_dir / "gold_test.jsonl", vocab
    )

    train_spacy = corpus_dir / "train.spacy"
    dev_spacy = corpus_dir / "dev.spacy"
    test_spacy = corpus_dir / "test.spacy"
    _write_docbin(train_all, train_spacy)
    _write_docbin(dev_all, dev_spacy)
    _write_docbin(test_all, test_spacy)

    print(
        f"[{lang}] Prepared DocBins: train={len(train_all)}, dev={len(dev_all)}, test={len(test_all)}",
        flush=True,
    )

    train_cmd = [
        sys.executable,
        "-m",
        "spacy",
        "train",
        str(config_path),
        "--output",
        str(trained_dir),
        "--paths.train",
        str(train_spacy),
        "--paths.dev",
        str(dev_spacy),
        "--code",
        str(code_path),
        "--gpu-id",
        str(gpu_id),
    ]
    if archetype == "A":
        train_cmd.extend(
            [
                "--nlp.tokenizer.@tokenizers",
                "community.PretokenizedTokenizer.v1",
                "--nlp.tokenizer.lang",
                lang,
            ]
        )
    if max_steps is not None:
        train_cmd.extend(["--training.max_steps", str(max_steps)])

    _run_checked(train_cmd, env)

    model_best_src = trained_dir / "model-best"
    if not model_best_src.is_dir():
        raise RuntimeError(f"[{lang}] spacy train did not produce '{model_best_src}'")

    final_lang_dir = output_dir / "cleanroom_trained" / lang
    shutil.rmtree(final_lang_dir, ignore_errors=True)
    final_lang_dir.mkdir(parents=True, exist_ok=True)

    eval_json_path = final_lang_dir / "eval_scores.json"
    if test_syn and test_ner:
        # Evaluate syntax and NER subsets independently so disjoint missing annotations do not dilute scores.
        test_syn_spacy = corpus_dir / "test_syntax.spacy"
        test_ner_spacy = corpus_dir / "test_ner.spacy"
        _write_docbin(test_syn, test_syn_spacy)
        _write_docbin(test_ner, test_ner_spacy)

        syn_scores_path = corpus_dir / "eval_syntax.json"
        ner_scores_path = corpus_dir / "eval_ner.json"
        for sub_spacy, sub_out in ((test_syn_spacy, syn_scores_path), (test_ner_spacy, ner_scores_path)):
            _run_checked(
                [
                    sys.executable,
                    "-m",
                    "spacy",
                    "evaluate",
                    str(model_best_src),
                    str(sub_spacy),
                    "--output",
                    str(sub_out),
                    "--code",
                    str(code_path),
                    "--gpu-id",
                    str(gpu_id),
                ],
                env,
            )
        merged_scores = json.loads(syn_scores_path.read_text(encoding="utf-8"))
        ner_scores = json.loads(ner_scores_path.read_text(encoding="utf-8"))
        for k in ("ents_p", "ents_r", "ents_f", "ents_per_type"):
            if ner_scores.get(k) is not None:
                merged_scores[k] = ner_scores[k]
        eval_json_path.write_text(
            json.dumps(merged_scores, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        _run_checked(
            [
                sys.executable,
                "-m",
                "spacy",
                "evaluate",
                str(model_best_src),
                str(test_spacy),
                "--output",
                str(eval_json_path),
                "--code",
                str(code_path),
                "--gpu-id",
                str(gpu_id),
            ],
            env,
        )

    eval_scores = json.loads(eval_json_path.read_text(encoding="utf-8"))
    final_model_best = final_lang_dir / "model-best"
    shutil.copytree(model_best_src, final_model_best)
    _finalize_model_best(final_model_best, config_path, sources_meta, eval_scores)
    print(f"[{lang}] Finalized cleanroom artifact at '{final_model_best}'", flush=True)


def package_cleanroom_archive(output_dir: Path) -> Path:
    trained_root = output_dir / "cleanroom_trained"
    archive_path = output_dir / "cleanroom_trained.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(trained_root, arcname="cleanroom_trained")
    print(
        f"Packaged trained outputs into '{archive_path}' ({archive_path.stat().st_size} bytes)",
        flush=True,
    )
    return archive_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train clean-room spaCy 3.8 CPU pipelines on Colab GPU using pretokenized boundaries."
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        required=True,
        help="Root directory of unpacked lang_archive_colab_bundle.tar.gz (contains recipes/ and data/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./colab_output"),
        help="Directory where cleanroom_trained/<lang>/model-best and cleanroom_trained.tar.gz are written.",
    )
    parser.add_argument(
        "--langs",
        type=str,
        default="all",
        help="Comma-separated language codes to train, or 'all' (ar,hu,id,la,sk,th,ur,vi).",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU device index passed to spacy train/evaluate (-1 for CPU).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional override for training.max_steps (for smoke testing).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.langs.strip().lower() == "all":
        langs = list(ALL_CLEANROOM_LANGS)
    else:
        langs = [x.strip() for x in args.langs.split(",") if x.strip()]
        unknown = [x for x in langs if x not in ALL_CLEANROOM_LANGS]
        if unknown:
            raise ValueError(
                f"Unsupported language code(s) {unknown}; expected subset of {ALL_CLEANROOM_LANGS}"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        train_language(
            lang=lang,
            bundle_dir=args.bundle_dir,
            output_dir=args.output_dir,
            gpu_id=args.gpu_id,
            max_steps=args.max_steps,
        )

    package_cleanroom_archive(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
