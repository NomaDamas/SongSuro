import torch

from songsuro.condition.model import ConditionalEncoder


def test_conditional_encoder_is_deterministic_without_dropout():
	encoder = ConditionalEncoder(hidden_size=64, prior_output_dim=80)
	source_mel = torch.randn(2, 128, 50)
	source_lyrics = ["hello world", "foo bar"]
	target_lyrics = ["yellow world", "foo baz"]

	cond_a, prior_mu_a, prior_logvar_a = encoder(
		source_lyrics=source_lyrics,
		target_lyrics=target_lyrics,
		source_mel=source_mel,
	)
	cond_b, prior_mu_b, prior_logvar_b = encoder(
		source_lyrics=source_lyrics,
		target_lyrics=target_lyrics,
		source_mel=source_mel,
	)

	assert cond_a.shape == (2, 64, 50)
	assert prior_mu_a.shape == (2, 80)
	assert prior_logvar_a.shape == (2, 80)
	assert torch.allclose(cond_a, cond_b)
	assert torch.allclose(prior_mu_a, prior_mu_b)
	assert torch.allclose(prior_logvar_a, prior_logvar_b)
