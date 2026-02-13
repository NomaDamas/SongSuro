from songsuro.data.lyrics_swap_sample import LyricsSwapSample
from songsuro.pipeline.generate_candidates import CandidateGenerator


def test_candidate_generator_invokes_sampler_k_times():
	calls = []

	def sampler(sample, seed):
		calls.append((sample.target_lyrics, seed))
		return f"/tmp/audio_{seed}.wav"

	generator = CandidateGenerator(policy_sampler=sampler, num_candidates=4)
	sample = LyricsSwapSample(
		source_audio_path="/tmp/source.wav",
		source_lyrics="old",
		target_lyrics="new",
	)
	candidates = generator.generate(sample)
	assert len(candidates) == 4
	assert calls == [("new", 0), ("new", 1), ("new", 2), ("new", 3)]
	assert candidates[0].audio_path.endswith("audio_0.wav")
