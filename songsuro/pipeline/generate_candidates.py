from typing import Callable

from songsuro.data.lyrics_swap_sample import GeneratedCandidate, LyricsSwapSample


PolicySampler = Callable[[LyricsSwapSample, int], str]


class CandidateGenerator:
	"""
	Generates multiple policy samples with deterministic seed indexing.
	"""

	def __init__(self, policy_sampler: PolicySampler, num_candidates: int = 4):
		if num_candidates < 2:
			raise ValueError("num_candidates must be >= 2 for preference training")
		self.policy_sampler = policy_sampler
		self.num_candidates = num_candidates

	def generate(self, sample: LyricsSwapSample, start_seed: int = 0):
		candidates: list[GeneratedCandidate] = []
		for seed in range(start_seed, start_seed + self.num_candidates):
			audio_path = self.policy_sampler(sample, seed)
			candidates.append(GeneratedCandidate(audio_path=audio_path, seed=seed))
		return candidates
