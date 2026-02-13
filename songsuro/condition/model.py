import torch
from torch import nn

from songsuro.condition.encoder.timbre import TimbreEncoder


def _string_batch_to_ids(
	texts: list[str], vocab_size: int, max_chars: int, device: torch.device
) -> torch.Tensor:
	ids = torch.zeros((len(texts), max_chars), dtype=torch.long, device=device)
	for i, text in enumerate(texts):
		for j, char in enumerate(text[:max_chars]):
			ids[i, j] = ord(char) % vocab_size
	return ids


class LyricsEncoder(nn.Module):
	def __init__(self, hidden_size: int, vocab_size: int = 256, max_chars: int = 256):
		super().__init__()
		self.hidden_size = hidden_size
		self.vocab_size = vocab_size
		self.max_chars = max_chars
		self.embedding = nn.Embedding(vocab_size, hidden_size)
		self.encoder = nn.GRU(
			input_size=hidden_size,
			hidden_size=hidden_size // 2,
			num_layers=1,
			bidirectional=True,
			batch_first=True,
		)

	def forward(self, texts: list[str], device: torch.device) -> torch.Tensor:
		token_ids = _string_batch_to_ids(
			texts=texts,
			vocab_size=self.vocab_size,
			max_chars=self.max_chars,
			device=device,
		)
		embedded = self.embedding(token_ids)
		encoded, _ = self.encoder(embedded)
		return encoded.mean(dim=1)


class ConditionalEncoder(nn.Module):
	"""
	Lyrics-swap condition encoder.
	Input:
	- source lyrics (for preserving timing structure)
	- target lyrics (for desired lexical content)
	- source mel (for timbre/prosody)
	Output:
	- sequence condition embedding for denoiser
	- latent prior mean and log-variance
	"""

	def __init__(self, hidden_size: int, prior_output_dim: int, mel_bins: int = 128):
		super().__init__()
		self.hidden_size = hidden_size
		self.prior_output_dim = prior_output_dim

		self.timbre_encoder = TimbreEncoder(hidden_size, vq_input_dim=mel_bins)
		self.lyrics_encoder = LyricsEncoder(hidden_size=hidden_size)
		self.prosody_proj = nn.Conv1d(mel_bins, hidden_size, kernel_size=1)
		self.condition_proj = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)

		prior_input_dim = hidden_size * 3
		self.prior_mu = nn.Linear(prior_input_dim, prior_output_dim)
		self.prior_logvar = nn.Linear(prior_input_dim, prior_output_dim)

	def forward(
		self,
		source_lyrics: list[str],
		target_lyrics: list[str],
		source_mel: torch.Tensor,
	):
		device = source_mel.device
		source_lyrics_embed = self.lyrics_encoder(source_lyrics, device=device)
		target_lyrics_embed = self.lyrics_encoder(target_lyrics, device=device)
		lyrics_delta = target_lyrics_embed - source_lyrics_embed

		timbre_embed = self.timbre_encoder.encode_spk_embed(source_mel).squeeze(-1)
		prosody = self.prosody_proj(source_mel)

		lyrics_condition = lyrics_delta.unsqueeze(-1).expand(-1, -1, prosody.shape[-1])
		timbre_condition = timbre_embed.unsqueeze(-1).expand(-1, -1, prosody.shape[-1])
		condition_embedding = self.condition_proj(
			prosody + lyrics_condition + timbre_condition
		)

		prior_input = torch.cat(
			[timbre_embed, source_lyrics_embed, target_lyrics_embed], dim=-1
		)
		prior_mu = self.prior_mu(prior_input)
		prior_logvar = torch.clamp(self.prior_logvar(prior_input), min=-5.0, max=5.0)
		return condition_embedding, prior_mu, prior_logvar
