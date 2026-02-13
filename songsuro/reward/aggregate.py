from dataclasses import dataclass


@dataclass(frozen=True)
class RewardWeights:
	lyric: float = 0.50
	timbre: float = 0.20
	melody: float = 0.15
	rhythm: float = 0.10
	style_quality: float = 0.05

	@classmethod
	def component_names(cls):
		return ("lyric", "timbre", "melody", "rhythm", "style_quality")


@dataclass(frozen=True)
class RewardThresholds:
	min_asr_confidence: float = 0.7
	max_clipping_ratio: float = 0.2
	min_audio_quality: float | None = None
	min_timbre: float | None = None
	min_melody: float | None = None
	min_rhythm: float | None = None


class AggregateReward:
	def __init__(
		self,
		weights: RewardWeights | None = None,
		thresholds: RewardThresholds | None = None,
	):
		self.weights = weights or RewardWeights()
		self.thresholds = thresholds or RewardThresholds()

	def _validate_components(self, reward_components: dict[str, float]):
		missing = [
			key
			for key in RewardWeights.component_names()
			if key not in reward_components
		]
		if missing:
			raise KeyError(f"Missing reward components: {missing}")

	@staticmethod
	def _clip_score(value: float) -> float:
		return max(0.0, min(1.0, float(value)))

	def compute(
		self,
		reward_components: dict[str, float],
		asr_confidence: float = 1.0,
		clipping_ratio: float = 0.0,
		audio_quality: float = 1.0,
	):
		self._validate_components(reward_components)
		reasons: list[str] = []

		if asr_confidence < self.thresholds.min_asr_confidence:
			reasons.append("low_asr_confidence")
		if clipping_ratio > self.thresholds.max_clipping_ratio:
			reasons.append("high_clipping_ratio")
		if (
			self.thresholds.min_audio_quality is not None
			and audio_quality < self.thresholds.min_audio_quality
		):
			reasons.append("low_audio_quality")
		if (
			self.thresholds.min_timbre is not None
			and reward_components["timbre"] < self.thresholds.min_timbre
		):
			reasons.append("low_timbre_similarity")
		if (
			self.thresholds.min_melody is not None
			and reward_components["melody"] < self.thresholds.min_melody
		):
			reasons.append("low_melody_similarity")
		if (
			self.thresholds.min_rhythm is not None
			and reward_components["rhythm"] < self.thresholds.min_rhythm
		):
			reasons.append("low_rhythm_similarity")

		score = (
			self.weights.lyric * self._clip_score(reward_components["lyric"])
			+ self.weights.timbre * self._clip_score(reward_components["timbre"])
			+ self.weights.melody * self._clip_score(reward_components["melody"])
			+ self.weights.rhythm * self._clip_score(reward_components["rhythm"])
			+ self.weights.style_quality
			* self._clip_score(reward_components["style_quality"])
		)
		accepted = len(reasons) == 0
		return (score if accepted else 0.0, accepted, reasons)
