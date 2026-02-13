import torch

from songsuro.reward.rhythm_reward import RhythmAlignmentReward


def test_rhythm_alignment_identical_onsets_scores_one():
	reward = RhythmAlignmentReward(max_offset=0.2)
	onsets = torch.tensor([0.1, 0.5, 1.0, 1.5])
	score = reward.compute(onsets, onsets)
	assert score == 1.0


def test_rhythm_alignment_penalizes_shifted_onsets():
	reward = RhythmAlignmentReward(max_offset=0.2)
	reference = torch.tensor([0.1, 0.5, 1.0, 1.5])
	shifted = torch.tensor([0.3, 0.8, 1.3, 1.8])
	score = reward.compute(reference, shifted)
	assert 0.0 <= score < 1.0
