from songsuro.reward.aggregate import AggregateReward, RewardThresholds, RewardWeights


def test_aggregate_reward_weighted_sum_without_rejection():
	aggregator = AggregateReward(
		weights=RewardWeights(
			lyric=0.5, timbre=0.3, melody=0.1, rhythm=0.1, style_quality=0.0
		),
		thresholds=RewardThresholds(min_asr_confidence=0.3, max_clipping_ratio=0.2),
	)
	components = {
		"lyric": 0.8,
		"timbre": 0.9,
		"melody": 0.7,
		"rhythm": 0.6,
		"style_quality": 0.0,
	}
	score, accepted, reasons = aggregator.compute(
		reward_components=components,
		asr_confidence=0.9,
		clipping_ratio=0.1,
	)
	assert accepted
	assert reasons == []
	assert score > 0.0


def test_aggregate_reward_rejects_low_asr_confidence():
	aggregator = AggregateReward(
		weights=RewardWeights(),
		thresholds=RewardThresholds(min_asr_confidence=0.7, max_clipping_ratio=0.2),
	)
	components = {
		"lyric": 0.8,
		"timbre": 0.8,
		"melody": 0.8,
		"rhythm": 0.8,
		"style_quality": 0.8,
	}
	score, accepted, reasons = aggregator.compute(
		reward_components=components,
		asr_confidence=0.2,
		clipping_ratio=0.0,
	)
	assert not accepted
	assert score == 0.0
	assert "low_asr_confidence" in reasons
