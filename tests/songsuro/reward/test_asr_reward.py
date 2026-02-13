import pytest

from songsuro.reward.asr_reward import ASRLyricReward, character_error_rate


def test_character_error_rate_exact_match_is_zero():
	assert character_error_rate("hello world", "hello world") == 0.0


def test_character_error_rate_reflects_edit_distance():
	cer = character_error_rate("abcd", "abed")
	assert cer == pytest.approx(0.25)


def test_asr_lyric_reward_confidence_gate():
	reward = ASRLyricReward(min_confidence=0.8)
	score = reward.compute(target_lyrics="hello", transcript="hello", confidence=0.5)
	assert score == 0.0


def test_asr_lyric_reward_perfect_match_scores_one():
	reward = ASRLyricReward(min_confidence=0.0)
	score = reward.compute(target_lyrics="hello", transcript="hello", confidence=1.0)
	assert score == pytest.approx(1.0)
