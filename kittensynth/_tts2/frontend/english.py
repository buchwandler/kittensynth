"""English G2P with KittenML's Misaki lexicon and a torch-free BART fallback.

The multilingual TTS 2 frontend uses Misaki for dictionary-backed English words,
then CMUdict, then the pinned BART grapheme-to-phoneme model exported to ONNX.
The BART ONNX graphs are packaged with KittenSynth; the CMUdict asset is loaded
from the selected KittenTTS 2 model repository.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DIGITS = "zero one two three four five six seven eight nine".split()
TRANSLIT = str.maketrans(
    {
        "ø": "o",
        "Ø": "O",
        "ß": "ss",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "’": "'",
    }
)


class Fallback:
    """Use CMUdict first, then the packaged greedy BART ONNX graphs."""

    RATING = 2

    def __init__(self, model_dir: str, cmu_lexicon: str):

        import onnxruntime as ort

        with open(cmu_lexicon, encoding="utf-8") as file:
            self.cmu: dict[str, str] = json.load(file)

        graph_dir = Path(model_dir)
        graph_names = ("encoder.onnx", "decoder_initial.onnx", "decoder_step.onnx")
        if not all((graph_dir / name).is_file() for name in graph_names):
            graph_dir = Path(__file__).resolve().parents[2] / "data" / "tts2_bart"
        if not all((graph_dir / name).is_file() for name in graph_names):
            raise FileNotFoundError(f"Kitten TTS 2 BART ONNX graphs not found in {graph_dir}")

        with open(graph_dir / "config.json", encoding="utf-8") as file:
            config = json.load(file)
        self.g2i = {char: index for index, char in enumerate(config["grapheme_chars"]) if index > 3}
        self.i2p = {index: char for index, char in enumerate(config["phoneme_chars"]) if index > 3}
        self.max_len = config["max_position_embeddings"]
        self.bos_token_id = config["bos_token_id"]
        self.eos_token_id = config["eos_token_id"]
        self.decoder_start_token_id = config["decoder_start_token_id"]
        self.forced_eos_token_id = config.get("forced_eos_token_id")
        letters = re.escape("".join(self.g2i))
        self._pieces = re.compile(rf"(\d+)|([{letters}]+)|(.)", re.S)
        self.encoder = ort.InferenceSession(
            str(graph_dir / "encoder.onnx"), providers=["CPUExecutionProvider"]
        )
        self.decoder_initial = ort.InferenceSession(
            str(graph_dir / "decoder_initial.onnx"), providers=["CPUExecutionProvider"]
        )
        self.decoder_step = ort.InferenceSession(
            str(graph_dir / "decoder_step.onnx"), providers=["CPUExecutionProvider"]
        )
        self._memo: dict[str, str] = {}
        self.used: list[tuple[str, str, str]] = []
        self.skipped: list[str] = []

    def reset(self) -> None:
        self.used, self.skipped = [], []

    def _generate(self, word: str) -> str:
        import numpy as np

        step = self.max_len - 2
        output: list[str] = []
        for start in range(0, len(word), step):
            source = np.asarray(
                [
                    [
                        self.bos_token_id,
                        *[self.g2i[char] for char in word[start : start + step]],
                        self.eos_token_id,
                    ]
                ],
                dtype=np.int64,
            )
            attention_mask = np.ones_like(source)
            hidden = self.encoder.run(
                ["encoder_hidden_states"],
                {"input_ids": source, "attention_mask": attention_mask},
            )[0]
            decoder_ids = np.asarray([[self.decoder_start_token_id]], dtype=np.int64)
            logits, past_key, past_value = self.decoder_initial.run(
                ["logits", "present_self_key", "present_self_value"],
                {
                    "decoder_input_ids": decoder_ids,
                    "encoder_hidden_states": hidden,
                    "attention_mask": attention_mask,
                },
            )
            generated = [self.decoder_start_token_id]
            while len(generated) < self.max_len:
                next_token = int(np.argmax(logits[0, -1]))
                generated.append(next_token)
                if next_token == self.eos_token_id:
                    break
                decoder_ids = np.asarray([[next_token]], dtype=np.int64)
                logits, past_key, past_value = self.decoder_step.run(
                    ["logits", "present_self_key", "present_self_value"],
                    {
                        "decoder_input_ids": decoder_ids,
                        "encoder_hidden_states": hidden,
                        "attention_mask": attention_mask,
                        "past_self_key": past_key,
                        "past_self_value": past_value,
                    },
                )
            if len(generated) == self.max_len and self.forced_eos_token_id is not None:
                generated[-1] = self.forced_eos_token_id
            output.append("".join(self.i2p.get(token, "") for token in generated))
        return "".join(output).replace("ɾ", "T").replace("ʔ", "t")

    def _bart(self, word: str) -> str:
        if word not in self._memo:
            self._memo[word] = self._generate(word)
        return self._memo[word]

    def _cmu(self, word: str) -> str | None:
        w = word.lower()
        if w in self.cmu:
            return self.cmu[w]
        if w.endswith("'s") and w[:-2] in self.cmu:
            stem = self.cmu[w[:-2]]
            return stem + ("s" if stem[-1] in "ptkfθ" else "ᵻz" if stem[-1] in "szʃʒʧʤ" else "z")
        return None

    def _word(self, word: str, sources: set[str]) -> str:
        ps = self._cmu(word)
        if ps is None and "-" in word:
            return " ".join(self._word(part, sources) for part in word.split("-") if part)
        sources.add("CMUdict" if ps else "BART")
        return ps or self._bart(word)

    def say(self, text: str) -> tuple[str, str]:
        text = unicodedata.normalize("NFKD", text.translate(TRANSLIT))
        text = "".join(char for char in text if not unicodedata.combining(char))
        output, sources = [], set[str]()
        for digits, letters, other in self._pieces.findall(text):
            if digits:
                output.append(" ".join(self._word(DIGITS[int(digit)], sources) for digit in digits))
            elif letters.strip(chr(39) + "-."):
                output.append(self._word(letters.strip(chr(39) + "-."), sources))
            elif other.strip():
                self.skipped.append(other)
        return " ".join(part for part in output if part), "+".join(sorted(sources))

    def __call__(self, token: Any) -> tuple[str | None, int | None]:
        phonemes, source = self.say(token.text)
        if not phonemes:
            self.skipped.append(token.text)
            return None, None
        self.used.append((token.text, phonemes, source))
        return phonemes, self.RATING


@dataclass
class G2PResult:
    text: str  # after tts_norm, what the G2P saw
    phonemes: str  # only symbols the model has a row for
    fallback: list[tuple[str, str, str]] = field(default_factory=list)  # (word, phonemes, source)
    skipped: list[str] = field(default_factory=list)  # text nothing could pronounce
    dropped: list[str] = field(default_factory=list)  # phoneme symbols outside the vocab


class EnglishG2P:
    """tts_norm -> misaki lexicon -> CMUdict -> BART -> the model's phoneme vocab."""

    def __init__(self, vocab: dict[str, int], g2p_dir: str) -> None:
        from misaki import en

        from . import phonemize_v1 as pm
        from .tts_norm import normalize

        self._pm, self._normalize = pm, normalize
        self.vocab = dict(vocab)
        self.fallback = Fallback(
            os.path.join(g2p_dir, "g2p_bart_en_us"),
            os.path.join(g2p_dir, "cmu_misaki_us.json"),
        )
        # unk="" because an unsayable token is reported through G2PResult.skipped
        # rather than marked in the phoneme string with a symbol the vocab lacks.
        self.g2p = en.G2P(trf=False, british=False, fallback=self.fallback, unk="")
        self._unsaid: list[str] = []

    def _run(self, text: str) -> tuple[str, list[Any]]:
        ps, tokens = self.g2p(text)
        self._unsaid = [tk.text for tk in tokens if tk.phonemes is None]
        return ps, tokens

    def __call__(self, text: str, normalise: bool = True) -> G2PResult:
        text = self._normalize(text) if normalise else text
        self.fallback.reset()
        # phonemize_lang applies the same FOLD table the training lists went through
        ps = self._pm.phonemize_lang(self._run, text, "en")
        dropped = sorted({c for c in ps if c not in self.vocab})
        if dropped:
            ps = "".join(c for c in ps if c in self.vocab)
        skipped = list(dict.fromkeys(self.fallback.skipped + self._unsaid))
        return G2PResult(text, ps, list(self.fallback.used), skipped, dropped)
