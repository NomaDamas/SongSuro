from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class QualityFilterThresholds:
	min_lyric_score: float = 0.7
	min_asr_confidence: float = 0.7
	max_clipping_ratio: float = 0.2
	min_rms: float = 0.05


@dataclass(frozen=True)
class QualityReport:
	accepted: bool
	reasons: list[str] = field(default_factory=list)
	clipping_ratio: float = 0.0
	rms: float = 0.0


def compute_clipping_ratio(audio: torch.Tensor, clip_threshold: float = 0.99) -> float:
	if audio.numel() == 0:
		return 1.0
	return (audio.abs() >= clip_threshold).float().mean().item()


def compute_rms(audio: torch.Tensor) -> float:
	if audio.numel() == 0:
		return 0.0
	return torch.sqrt(torch.mean(audio.float() ** 2)).item()


class QualityFilter:
	def __init__(self, thresholds: QualityFilterThresholds):
		self.thresholds = thresholds

	def evaluate(
		self, audio: torch.Tensor, lyric_score: float, asr_confidence: float
	) -> QualityReport:
		reasons: list[str] = []
		clipping_ratio = compute_clipping_ratio(audio)
		rms = compute_rms(audio)

		if lyric_score < self.thresholds.min_lyric_score:
			reasons.append("low_lyric_score")
		if asr_confidence < self.thresholds.min_asr_confidence:
			reasons.append("low_asr_confidence")
		if clipping_ratio > self.thresholds.max_clipping_ratio:
			reasons.append("high_clipping_ratio")
		if rms < self.thresholds.min_rms:
			reasons.append("low_rms")

		return QualityReport(
			accepted=len(reasons) == 0,
			reasons=reasons,
			clipping_ratio=clipping_ratio,
			rms=rms,
		)
