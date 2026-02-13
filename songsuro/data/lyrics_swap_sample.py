from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LyricsSwapSample:
	"""
	Minimal context object for lyrics-swap candidate generation.
	"""

	source_audio_path: str
	source_lyrics: str
	target_lyrics: str
	metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedCandidate:
	"""
	One generated audio candidate for a lyrics-swap sample.
	"""

	audio_path: str
	seed: int
	reward: dict[str, float] = field(default_factory=dict)
