import torch

from songsuro.pipeline.filter_quality import QualityFilter, QualityFilterThresholds


def test_quality_filter_accepts_good_candidate():
	thresholds = QualityFilterThresholds(
		min_lyric_score=0.7,
		min_asr_confidence=0.7,
		max_clipping_ratio=0.2,
		min_rms=0.05,
	)
	filterer = QualityFilter(thresholds)
	audio = torch.full((1, 1600), 0.1)
	report = filterer.evaluate(audio=audio, lyric_score=0.9, asr_confidence=0.8)
	assert report.accepted
	assert report.reasons == []


def test_quality_filter_rejects_multiple_violations():
	thresholds = QualityFilterThresholds(
		min_lyric_score=0.9,
		min_asr_confidence=0.8,
		max_clipping_ratio=0.05,
		min_rms=0.2,
	)
	filterer = QualityFilter(thresholds)
	audio = torch.cat([torch.ones(1, 200), torch.zeros(1, 1400)], dim=-1)
	report = filterer.evaluate(audio=audio, lyric_score=0.5, asr_confidence=0.2)
	assert not report.accepted
	assert "low_lyric_score" in report.reasons
	assert "low_asr_confidence" in report.reasons
