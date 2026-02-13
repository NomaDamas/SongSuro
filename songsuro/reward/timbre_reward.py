from typing import Callable

import torch
import torch.nn.functional as F
import torchaudio


def _to_mono(audio: torch.Tensor) -> torch.Tensor:
	if audio.ndim == 1:
		return audio.unsqueeze(0)
	if audio.ndim == 2 and audio.shape[0] > 1:
		return audio.mean(dim=0, keepdim=True)
	if audio.ndim == 2:
		return audio
	return audio.reshape(1, -1)


def _mfcc_embedding(audio: torch.Tensor, sample_rate: int = 24_000) -> torch.Tensor:
	waveform = _to_mono(audio).float()
	if waveform.numel() == 0:
		return torch.zeros(80)

	mfcc_transform = torchaudio.transforms.MFCC(
		sample_rate=sample_rate,
		n_mfcc=40,
		log_mels=True,
	)
	mfcc = mfcc_transform(waveform)  # [1, 40, T]
	delta = torchaudio.functional.compute_deltas(mfcc)
	features = torch.cat([mfcc, delta], dim=1).squeeze(0)  # [80, T]
	mean = features.mean(dim=-1)
	std = features.std(dim=-1, unbiased=False)
	embedding = torch.cat([mean, std], dim=0)  # [160]
	return F.normalize(embedding, dim=0)


class TimbreSimilarityReward:
	def __init__(
		self,
		embedding_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
	):
		self.embedding_fn = embedding_fn or _mfcc_embedding

	def compute(
		self, source_audio: torch.Tensor, generated_audio: torch.Tensor
	) -> float:
		source_emb = self.embedding_fn(source_audio)
		generated_emb = self.embedding_fn(generated_audio)
		cosine = F.cosine_similarity(
			source_emb.unsqueeze(0), generated_emb.unsqueeze(0)
		).item()
		return float(max(0.0, min(1.0, (cosine + 1.0) * 0.5)))
