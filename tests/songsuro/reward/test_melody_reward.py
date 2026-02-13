import pytest
import torch

from songsuro.reward.melody_reward import MelodySimilarityReward, cents_rmse


def test_cents_rmse_zero_for_identical_f0():
	f0 = torch.tensor([220.0, 220.0, 330.0])
	assert cents_rmse(f0, f0) == pytest.approx(0.0)


def test_melody_similarity_score_range_and_order():
	reward = MelodySimilarityReward(max_cents_rmse=300.0)
	reference = torch.tensor([220.0, 246.94, 261.63, 293.66])
	close = torch.tensor([221.0, 248.0, 262.0, 295.0])
	far = torch.tensor([330.0, 370.0, 415.0, 440.0])
	close_score = reward.compute(reference, close)
	far_score = reward.compute(reference, far)
	assert 0.0 <= close_score <= 1.0
	assert 0.0 <= far_score <= 1.0
	assert close_score > far_score
