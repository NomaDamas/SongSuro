import torch
from torch import nn

from songsuro.models_rl import SongsuroPreferenceTrainer


class DummyPolicy(nn.Module):
	def __init__(self):
		super().__init__()
		self.linear = nn.Linear(4, 1)

	def preference_logprob(self, context, sample):
		return self.linear(context + sample).squeeze(-1)


def test_preference_trainer_uses_dpo_logprob_objective():
	policy = DummyPolicy()
	reference = DummyPolicy()
	trainer = SongsuroPreferenceTrainer(
		policy_model=policy, reference_model=reference, beta=0.5
	)
	batch = {
		"context": torch.randn(3, 4),
		"chosen": torch.randn(3, 4),
		"rejected": torch.randn(3, 4),
	}
	loss = trainer.training_step(batch, 0)
	assert loss.ndim == 0
	assert torch.isfinite(loss)


def test_preference_trainer_requires_logprob_interface():
	class BadPolicy(nn.Module):
		def forward(self, context, sample):
			return context + sample

	with torch.no_grad():
		trainer = SongsuroPreferenceTrainer(
			policy_model=BadPolicy(), reference_model=BadPolicy()
		)
		batch = {
			"context": torch.randn(2, 4),
			"chosen": torch.randn(2, 4),
			"rejected": torch.randn(2, 4),
		}
		try:
			trainer.training_step(batch, 0)
		except AttributeError as exc:
			assert "preference_logprob" in str(exc)
		else:
			raise AssertionError(
				"Expected an AttributeError when policy lacks preference_logprob"
			)
