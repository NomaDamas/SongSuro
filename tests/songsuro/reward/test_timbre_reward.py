import torch

from songsuro.reward.timbre_reward import TimbreSimilarityReward


def test_timbre_similarity_identical_audio_is_high():
	reward = TimbreSimilarityReward()
	audio = torch.randn(1, 2000)
	score = reward.compute(audio, audio)
	assert 0.99 <= score <= 1.0


def test_timbre_similarity_different_audio_is_lower():
	reward = TimbreSimilarityReward()
	audio_a = torch.ones(1, 2000)
	audio_b = torch.cat([torch.ones(1, 1000), -torch.ones(1, 1000)], dim=-1)
	score_a = reward.compute(audio_a, audio_a)
	score_b = reward.compute(audio_a, audio_b)
	assert score_b < score_a
