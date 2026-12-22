from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from .errors import InvalidSpeedError, InvalidSynthesisConfigError
from .voice_level import VoiceLevelConfig


@dataclass(frozen=True, slots=True)
class SynthesisConfig:
    speed: float = 1.0
    voice_level: VoiceLevelConfig = field(default_factory=VoiceLevelConfig)
    long_text_split: Literal["none", "sentence"] = "none"

    def validated(self) -> SynthesisConfig:
        value = float(self.speed)
        if not math.isfinite(value) or value <= 0:
            raise InvalidSpeedError("speed must be a finite positive number")
        if not isinstance(self.voice_level, VoiceLevelConfig):
            raise InvalidSynthesisConfigError("voice_level must be a VoiceLevelConfig")
        if self.long_text_split not in ("none", "sentence"):
            raise InvalidSynthesisConfigError("long_text_split must be 'none' or 'sentence'")
        return SynthesisConfig(
            speed=value,
            voice_level=self.voice_level,
            long_text_split=self.long_text_split,
        )
