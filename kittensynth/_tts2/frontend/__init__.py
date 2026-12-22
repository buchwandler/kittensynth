"""Kitten TTS 2 text-to-phoneme frontend with the training-time splitting rules.

English uses TTS normalization, Misaki, CMUdict, and BART. Other languages use the
pinned v1/v2 mappings and language-specific G2P implementations. The selected family
vocabulary determines which phoneme symbols are retained.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from .english import EnglishG2P, G2PResult

MAX_PHON = 350  # p90 phoneme length of the training lists
SENT_MULTI = re.compile(r"(?<=[.!?…।])\s+|(?<=[。！？])")


class LangG2P:
    """One non-English language as in training."""

    def __init__(self, lang: str, phon: str, vocab: dict[str, int]) -> None:
        from . import phonemize_v1, phonemize_v2

        self.lang, self.mod = lang, (phonemize_v1 if phon == "v1" else phonemize_v2)
        self.vocab = vocab
        self.g2p = self.mod.get_g2p(lang)

    def __call__(self, text: str, normalise: bool = True) -> G2PResult:
        ps = self.mod.phonemize_lang(self.g2p, text, self.lang)
        dropped = sorted({c for c in ps if c not in self.vocab})
        if dropped:
            ps = "".join(c for c in ps if c in self.vocab)
        return G2PResult(text, ps, [], [], dropped)


def _wrap(ps: str) -> Iterator[str]:
    """Cut one over-long phoneme string at spaces."""
    while len(ps) > MAX_PHON:
        cut = ps.rfind(" ", 0, MAX_PHON)
        cut = cut if cut > 0 else MAX_PHON
        yield ps[:cut]
        ps = ps[cut:].strip()
    if ps:
        yield ps


def front_end(g2p: Any, text: str) -> tuple[list[str], G2PResult]:
    """text -> (phoneme chunks, G2PResult). Text of up to MAX_PHON phonemes is one G2P call."""
    whole = g2p(text)
    if len(whole.phonemes) <= MAX_PHON:
        return ([whole.phonemes] if whole.phonemes else []), whole
    chunks, cur = [], ""
    rep: dict[str, list[Any]] = dict(fallback=[], skipped=[], dropped=[])
    for sent in SENT_MULTI.split(whole.text):
        if not sent.strip():
            continue
        r = g2p(sent, normalise=False)
        for k in rep:
            rep[k] += [x for x in getattr(r, k) if x not in rep[k]]
        for ps in _wrap(r.phonemes):
            if cur and len(cur) + 1 + len(ps) > MAX_PHON:
                chunks.append(cur)
                cur = ps
            else:
                cur = f"{cur} {ps}".strip()
    if cur:
        chunks.append(cur)
    whole.phonemes = " | ".join(chunks)
    whole.fallback, whole.skipped, whole.dropped = (rep[k] for k in rep)
    return chunks, whole


class Frontend:
    """Model-local vocabulary and G2P objects for one Kitten TTS 2 family."""

    def __init__(self, phonemizer_version: str, vocab: dict[str, int], g2p_dir: str) -> None:
        self.phon, self.vocab, self.g2p_dir = phonemizer_version, dict(vocab), g2p_dir
        self._g2p: dict[str, Any] = {}

    def g2p(self, lang: str) -> Any:
        if lang not in self._g2p:
            if lang == "en":
                # English always filters with v1 symbols, even for mini's extra v2
                # symbol at id 29. Mini applies the v2 folds after phonemization.
                v1 = {k: v for k, v in self.vocab.items() if k != "\u0289"}
                self._g2p[lang] = EnglishG2P(v1, self.g2p_dir)
            else:
                self._g2p[lang] = LangG2P(lang, self.phon, self.vocab)
        return self._g2p[lang]

    def __call__(self, text: str, lang: str) -> tuple[list[str], G2PResult]:
        """text -> (phoneme chunks, G2PResult)."""
        chunks, rep = front_end(self.g2p(lang), text or "")
        if lang == "en" and self.phon == "v2":
            from . import phonemize_v2

            chunks = [phonemize_v2.fold_extra(c) for c in chunks]
        return chunks, rep


__all__ = ["Frontend", "G2PResult", "MAX_PHON"]
