from dataclasses import dataclass


DEFAULT_PASS_THRESHOLDS = {
	"lyric": 0.80,
	"timbre": 0.80,
	"melody": 0.75,
	"rhythm": 0.75,
	"invalid_audio": 0.01,
}


@dataclass(frozen=True)
class BenchmarkResult:
	metrics: dict[str, float]
	passed: dict[str, bool]


def _mean(values: list[float]) -> float:
	return float(sum(values) / max(len(values), 1))


def evaluate_lyrics_swap_predictions(
	predictions: list[dict[str, float]],
	pass_thresholds: dict[str, float] | None = None,
) -> BenchmarkResult:
	if len(predictions) == 0:
		raise ValueError("predictions must not be empty")

	thresholds = pass_thresholds or DEFAULT_PASS_THRESHOLDS
	metric_names = ("lyric", "timbre", "melody", "rhythm", "invalid_audio")

	metrics = {
		name: _mean([float(item.get(name, 0.0)) for item in predictions])
		for name in metric_names
	}
	passed = {
		"lyric_improvement_target": metrics["lyric"] >= thresholds["lyric"],
		"timbre_similarity_guardrail": metrics["timbre"] >= thresholds["timbre"],
		"melody_guardrail": metrics["melody"] >= thresholds["melody"],
		"rhythm_guardrail": metrics["rhythm"] >= thresholds["rhythm"],
		"invalid_audio_rate_guardrail": metrics["invalid_audio"]
		<= thresholds["invalid_audio"],
	}
	passed["overall"] = all(passed.values())
	return BenchmarkResult(metrics=metrics, passed=passed)
