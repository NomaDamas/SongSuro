from songsuro.evaluation.lyrics_swap_benchmark import evaluate_lyrics_swap_predictions


def test_benchmark_aggregation_and_pass_flags():
	predictions = [
		{
			"lyric": 0.9,
			"timbre": 0.85,
			"melody": 0.8,
			"rhythm": 0.8,
			"invalid_audio": 0.0,
		},
		{
			"lyric": 0.8,
			"timbre": 0.83,
			"melody": 0.78,
			"rhythm": 0.79,
			"invalid_audio": 0.0,
		},
	]
	result = evaluate_lyrics_swap_predictions(predictions)
	assert result.metrics["lyric"] > 0.0
	assert "lyric_improvement_target" in result.passed
