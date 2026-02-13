from songsuro.reward.aggregate import AggregateReward, RewardThresholds, RewardWeights
from songsuro.reward.asr_reward import ASRLyricReward
from songsuro.reward.melody_reward import MelodySimilarityReward
from songsuro.reward.rhythm_reward import RhythmAlignmentReward
from songsuro.reward.timbre_reward import TimbreSimilarityReward

__all__ = [
	"ASRLyricReward",
	"TimbreSimilarityReward",
	"MelodySimilarityReward",
	"RhythmAlignmentReward",
	"AggregateReward",
	"RewardWeights",
	"RewardThresholds",
]
