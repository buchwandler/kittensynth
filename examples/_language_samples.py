"""Shared multilingual Kitten TTS 2 listening examples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kittensynth import KittenVoice, SynthesisConfig, VoiceLevelConfig

if __package__:
    from ._output import artefact_path
else:
    from _output import artefact_path


@dataclass(frozen=True, slots=True)
class ModelChoice:
    model_id: str
    voice: str


@dataclass(frozen=True, slots=True)
class LanguageSample:
    text: str
    families: tuple[tuple[str, ModelChoice], ...]


LANGUAGE_SAMPLES = {
    "da": LanguageSample(
        "Hej! Dette er en kort dansk stemmeprøve fra KittenSynth.",
        (("mini", ModelChoice("kitten-tts-2-mini-da-int8", "da-freja")),),
    ),
    "de": LanguageSample(
        "Guten Tag! Dies ist eine kurze deutsche Hörprobe von KittenSynth.",
        (
            ("nano", ModelChoice("kitten-tts-2-nano-de-int8", "de-anna")),
            ("pico", ModelChoice("kitten-tts-2-pico-de-int8", "de-anna")),
            ("mini", ModelChoice("kitten-tts-2-mini-de-int8", "de-greta")),
        ),
    ),
    "en": LanguageSample(
        "Hello! This is a short English listening sample from KittenSynth.",
        (
            ("nano", ModelChoice("kitten-tts-2-nano-en-int8", "en-edith")),
            ("pico", ModelChoice("kitten-tts-2-pico-en-int8", "en-edith")),
            ("mini", ModelChoice("kitten-tts-2-mini-en-int8", "en-edith")),
        ),
    ),
    "es": LanguageSample(
        "¡Hola! Esta es una breve muestra de voz en español de KittenSynth.",
        (
            ("nano", ModelChoice("kitten-tts-2-nano-es-int8", "es-sofia")),
            ("pico", ModelChoice("kitten-tts-2-pico-es-int8", "es-sofia")),
            ("mini", ModelChoice("kitten-tts-2-mini-es-int8", "es-carmen")),
        ),
    ),
    "fi": LanguageSample(
        "Hei! Tämä on lyhyt suomenkielinen ääninäyte KittenSynthistä.",
        (("mini", ModelChoice("kitten-tts-2-mini-fi-int8", "fi-aino")),),
    ),
    "fr": LanguageSample(
        "Bonjour ! Voici un court extrait vocal français de KittenSynth.",
        (
            ("nano", ModelChoice("kitten-tts-2-nano-fr-int8", "fr-juliette")),
            ("pico", ModelChoice("kitten-tts-2-pico-fr-int8", "fr-amelie")),
            ("mini", ModelChoice("kitten-tts-2-mini-fr-int8", "fr-chloe")),
        ),
    ),
    "hi": LanguageSample(
        "नमस्ते! यह KittenSynth का एक छोटा हिंदी आवाज़ नमूना है।",
        (
            ("nano", ModelChoice("kitten-tts-2-nano-hi-int8", "hi-ananya")),
            ("pico", ModelChoice("kitten-tts-2-pico-hi-int8", "hi-arjun")),
            ("mini", ModelChoice("kitten-tts-2-mini-hi-int8", "hi-ananya")),
        ),
    ),
    "it": LanguageSample(
        "Ciao! Questo è un breve esempio vocale in italiano di KittenSynth.",
        (
            ("nano", ModelChoice("kitten-tts-2-nano-it-int8", "it-alessandro")),
            ("pico", ModelChoice("kitten-tts-2-pico-it-int8", "it-alessandro")),
            ("mini", ModelChoice("kitten-tts-2-mini-it-int8", "it-chiara")),
        ),
    ),
    "ja": LanguageSample(
        "こんにちは。これは KittenSynth の短い日本語音声サンプルです。",
        (("mini", ModelChoice("kitten-tts-2-mini-ja-int8", "ja-aoi")),),
    ),
    "ko": LanguageSample(
        "안녕하세요! KittenSynth의 짧은 한국어 음성 샘플입니다.",
        (("mini", ModelChoice("kitten-tts-2-mini-ko-int8", "ko-seoyeon")),),
    ),
    "nl": LanguageSample(
        "Hallo! Dit is een kort Nederlandstalig stemvoorbeeld van KittenSynth.",
        (("mini", ModelChoice("kitten-tts-2-mini-nl-int8", "nl-fenna")),),
    ),
    "pt": LanguageSample(
        "Olá! Esta é uma breve amostra de voz em português do KittenSynth.",
        (
            ("nano", ModelChoice("kitten-tts-2-nano-pt-int8", "pt-caio")),
            ("pico", ModelChoice("kitten-tts-2-pico-pt-int8", "pt-caio")),
            ("mini", ModelChoice("kitten-tts-2-mini-pt-int8", "pt-beatriz")),
        ),
    ),
    "ru": LanguageSample(
        "Здравствуйте! Это короткий образец русской речи от KittenSynth.",
        (
            ("nano", ModelChoice("kitten-tts-2-nano-ru-int8", "ru-alexei")),
            ("pico", ModelChoice("kitten-tts-2-pico-ru-int8", "ru-alexei")),
            ("mini", ModelChoice("kitten-tts-2-mini-ru-int8", "ru-anastasia")),
        ),
    ),
    "sv": LanguageSample(
        "Hej! Det här är ett kort svenskt röstprov från KittenSynth.",
        (("mini", ModelChoice("kitten-tts-2-mini-sv-int8", "sv-astrid")),),
    ),
    "sw": LanguageSample(
        "Habari! Huu ni mfano mfupi wa sauti ya Kiswahili kutoka KittenSynth.",
        (("mini", ModelChoice("kitten-tts-2-mini-sw-int8", "sw-neema")),),
    ),
    "tr": LanguageSample(
        "Merhaba! Bu, KittenSynth'ten kısa bir Türkçe ses örneğidir.",
        (("mini", ModelChoice("kitten-tts-2-mini-tr-int8", "tr-elif")),),
    ),
}


def run_language(language: str) -> int:
    """Synthesize a sample for every family available in one language."""
    sample = LANGUAGE_SAMPLES[language]
    config = SynthesisConfig(
        speed=1.0,
        voice_level=VoiceLevelConfig(mode="calibrated"),
    )

    for family, choice in sample.families:
        with KittenVoice.from_pretrained(choice.model_id) as model:
            result = model.synthesize_prepared(sample.text, voice=choice.voice, config=config)
            wav_path = artefact_path(Path(f"language_{language}") / f"{family}-{language}.wav")
            result.save_wav(wav_path)
            print(f"Model: {model.model_id}\nVoice: {result.voice}\nWAV: {wav_path}")

    return 0
