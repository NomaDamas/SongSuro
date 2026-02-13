import tempfile

import pytest
import torch

from songsuro.autoencoder.models import Autoencoder
from songsuro.models import Songsuro


@pytest.fixture
def mock_autoencoder_checkpoint_path():
	with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
		mock_autoencoder = Autoencoder()
		torch.save(mock_autoencoder.state_dict(), tmp.name)
		yield tmp.name


def _dummy_batch(batch_size: int = 2, n_mels: int = 128, seq_len: int = 64):
	source_mel = torch.randn(batch_size, n_mels, seq_len)
	target_mel = torch.randn(batch_size, n_mels, seq_len)
	source_lyrics = [f"source line {i}" for i in range(batch_size)]
	target_lyrics = [f"target line {i}" for i in range(batch_size)]
	return {
		"source_mel_spectrogram": source_mel,
		"target_mel_spectrogram": target_mel,
		"source_lyrics": source_lyrics,
		"target_lyrics": target_lyrics,
		"sample_rates": torch.tensor([44_100 for _ in range(batch_size)]),
	}


def test_songsuro_initialization_registers_noise_buffers(
	mock_autoencoder_checkpoint_path,
):
	model = Songsuro(
		latent_dim=80,
		condition_dim=128,
		autoencoder_checkpoint_path=str(mock_autoencoder_checkpoint_path),
	)
	buffer_names = dict(model.named_buffers())
	assert "betas" in buffer_names
	assert "alphas_cumprod" in buffer_names


def test_songsuro_training_step_uses_lyrics_swap_fields(
	mock_autoencoder_checkpoint_path,
):
	model = Songsuro(
		latent_dim=80,
		condition_dim=128,
		autoencoder_checkpoint_path=mock_autoencoder_checkpoint_path,
	)
	batch = _dummy_batch()
	loss = model.training_step(batch, 0)
	assert isinstance(loss, torch.Tensor)
	assert loss.ndim == 0
	assert torch.isfinite(loss)


def test_songsuro_forward_returns_generated_audio(mock_autoencoder_checkpoint_path):
	model = Songsuro(
		latent_dim=80,
		condition_dim=128,
		autoencoder_checkpoint_path=mock_autoencoder_checkpoint_path,
	)
	batch = _dummy_batch(batch_size=1)
	result = model(batch)
	assert "pred" in result
	assert result["pred"].ndim == 2
