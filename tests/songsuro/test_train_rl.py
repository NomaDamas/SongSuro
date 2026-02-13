from songsuro.train_rl import build_preference_pairs


def test_build_preference_pairs_applies_margin_and_quality_filters():
	sample = {
		"source_audio_path": "/tmp/source.wav",
		"source_lyrics": "old",
		"target_lyrics": "new",
		"candidates": [
			{
				"audio_path": "/tmp/a.wav",
				"accepted": True,
				"asr_confidence": 0.95,
				"reward": {"aggregate": 0.45},
			},
			{
				"audio_path": "/tmp/b.wav",
				"accepted": True,
				"asr_confidence": 0.96,
				"reward": {"aggregate": 0.90},
			},
			{
				"audio_path": "/tmp/c.wav",
				"accepted": False,
				"asr_confidence": 0.99,
				"reward": {"aggregate": 0.10},
			},
		],
	}
	pairs = build_preference_pairs(
		[sample],
		min_reward_margin=0.2,
		min_asr_confidence=0.9,
	)
	assert len(pairs) == 1
	pair = pairs[0]
	assert pair["chosen_audio_path"] == "/tmp/b.wav"
	assert pair["rejected_audio_path"] == "/tmp/a.wav"
	assert pair["reward_margin"] == 0.45


def test_build_preference_pairs_skips_small_margin():
	sample = {
		"source_audio_path": "/tmp/source.wav",
		"source_lyrics": "old",
		"target_lyrics": "new",
		"candidates": [
			{
				"audio_path": "/tmp/a.wav",
				"accepted": True,
				"asr_confidence": 0.95,
				"reward": {"aggregate": 0.75},
			},
			{
				"audio_path": "/tmp/b.wav",
				"accepted": True,
				"asr_confidence": 0.96,
				"reward": {"aggregate": 0.80},
			},
		],
	}
	pairs = build_preference_pairs(
		[sample],
		min_reward_margin=0.1,
		min_asr_confidence=0.9,
	)
	assert pairs == []
