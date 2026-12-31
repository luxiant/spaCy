"""Lookup-backed spaCy 3.8 tokenizer reproducing morpheme_segmentation boundaries during GPU training."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import spacy
import srsly
from spacy.language import Language
from spacy.tokens import Doc

_LOOKUP_CACHE: Dict[str, Dict[str, Tuple[List[str], List[bool]]]] = {}
_FALLBACK_PATTERN = re.compile(r"\S+|\s+")


def _load_lookup_dir(directory: str) -> Dict[str, Tuple[List[str], List[bool]]]:
    resolved = str(Path(directory).resolve())
    cached = _LOOKUP_CACHE.get(resolved)
    if cached is not None:
        return cached

    table: Dict[str, Tuple[List[str], List[bool]]] = {}
    dir_path = Path(resolved)
    if not dir_path.is_dir():
        raise FileNotFoundError(
            f"SPACY_PRETOKENIZED_LOOKUP_DIR does not exist or is not a directory: '{resolved}'"
        )

    jsonl_files = sorted(dir_path.glob("tokens_*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(
            f"No tokens_*.jsonl files found in SPACY_PRETOKENIZED_LOOKUP_DIR '{resolved}'"
        )

    for jsonl_path in jsonl_files:
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                text = record["text"]
                words = record["words"]
                spaces = record["spaces"]
                table[text] = (words, spaces)

    _LOOKUP_CACHE[resolved] = table
    return table


def _lossless_fallback_tokens(text: str) -> Tuple[List[str], List[bool]]:
    """Tokenize unseen text without dropping or altering any character."""
    chunks = [m.group(0) for m in _FALLBACK_PATTERN.finditer(text)]
    words: List[str] = []
    spaces: List[bool] = []
    idx = 0
    total = len(chunks)
    while idx < total:
        chunk = chunks[idx]
        if not chunk[0].isspace():
            if idx + 1 < total and chunks[idx + 1] == " ":
                words.append(chunk)
                spaces.append(True)
                idx += 2
                continue
            if idx + 1 < total and chunks[idx + 1].startswith(" "):
                words.append(chunk)
                spaces.append(True)
                chunks[idx + 1] = chunks[idx + 1][1:]
                idx += 1
                continue
            words.append(chunk)
            spaces.append(False)
            idx += 1
        else:
            words.append(chunk)
            spaces.append(False)
            idx += 1
    return words, spaces


class PretokenizedLookupTokenizer:
    """Callable spaCy tokenizer backed by pre-extracted Rust segmenter boundaries."""

    def __init__(
        self,
        vocab: spacy.vocab.Vocab,
        lang: str,
        granularity: Optional[str] = None,
    ) -> None:
        self.vocab = vocab
        self.lang = lang
        self.granularity = granularity
        self._lookup_dir = os.environ.get("SPACY_PRETOKENIZED_LOOKUP_DIR", "").strip()
        self._table: Dict[str, Tuple[List[str], List[bool]]] = (
            _load_lookup_dir(self._lookup_dir) if self._lookup_dir else {}
        )

    def _ensure_loaded(self) -> None:
        env_dir = os.environ.get("SPACY_PRETOKENIZED_LOOKUP_DIR", "").strip()
        if env_dir and env_dir != self._lookup_dir:
            self._lookup_dir = env_dir
            self._table = _load_lookup_dir(env_dir)

    def __call__(self, text: str) -> Doc:
        if not text:
            return Doc(self.vocab)
        self._ensure_loaded()
        entry = self._table.get(text)
        if entry is not None:
            words, spaces = entry
            return Doc(self.vocab, words=words, spaces=spaces)
        words, spaces = _lossless_fallback_tokens(text)
        return Doc(self.vocab, words=words, spaces=spaces)

    def pipe(self, texts, batch_size: int = 256, **kwargs):
        for text in texts:
            yield self(text)

    def score(self, examples, **kwargs):
        from spacy.scorer import Scorer

        return Scorer.score_tokenization(examples)

    def to_bytes(self, **kwargs) -> bytes:
        payload = {"lang": self.lang, "granularity": self.granularity}
        return srsly.msgpack_dumps(payload)

    def from_bytes(self, data: bytes, **kwargs) -> "PretokenizedLookupTokenizer":
        payload = srsly.msgpack_loads(data)
        if isinstance(payload, dict):
            self.lang = str(payload.get("lang", self.lang))
            gran = payload.get("granularity")
            self.granularity = str(gran) if gran is not None else None
        self._ensure_loaded()
        return self

    def to_disk(self, path, **kwargs) -> None:
        target = Path(path)
        if target.is_dir():
            target = target / "tokenizer"
        srsly.write_msgpack(target, {"lang": self.lang, "granularity": self.granularity})

    def from_disk(self, path, **kwargs) -> "PretokenizedLookupTokenizer":
        target = Path(path)
        if target.is_dir():
            target = target / "tokenizer"
        if target.is_file():
            payload = srsly.read_msgpack(target)
            if isinstance(payload, dict):
                self.lang = str(payload.get("lang", self.lang))
                gran = payload.get("granularity")
                self.granularity = str(gran) if gran is not None else None
        self._ensure_loaded()
        return self


@spacy.registry.tokenizers("morpheme_segmentation.SegmenterTokenizer.v1")
def create_morpheme_segmenter_tokenizer(lang: str, granularity: str = "word_with_morph"):
    def make_tokenizer(nlp: Language) -> PretokenizedLookupTokenizer:
        return PretokenizedLookupTokenizer(nlp.vocab, lang=lang, granularity=granularity)

    return make_tokenizer


@spacy.registry.tokenizers("community.PretokenizedTokenizer.v1")
def create_pretokenized_rulepack_tokenizer(
    lang: str, granularity: Optional[str] = None
):
    def make_tokenizer(nlp: Language) -> PretokenizedLookupTokenizer:
        return PretokenizedLookupTokenizer(nlp.vocab, lang=lang, granularity=granularity)

    return make_tokenizer
