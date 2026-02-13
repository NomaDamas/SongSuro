from typing import List

import torch
from transformers import AutoTokenizer

from songsuro.utils.g2p import NeuralG2P, SUPPORT_LANGUAGE


class LyricsEncoder:
	def __init__(self, language: SUPPORT_LANGUAGE = "kor", embedding_dim: int = 256):
		self.tokenizer = AutoTokenizer.from_pretrained("vinai/xphonebert-base")
		self.g2p_model = NeuralG2P()
		self.language = language
		self.embedding_dim = embedding_dim
		self._frequencies = torch.linspace(0.001, 0.05, embedding_dim)

	def _token_embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
		# Deterministic sinusoidal token embedding without a heavyweight encoder model.
		token_ids = token_ids.float().unsqueeze(-1)
		return torch.sin(token_ids * self._frequencies.to(token_ids.device))

	def inference(self, lyrics_list: List[str]) -> torch.Tensor:
		phoneme_strings = self.g2p_model.encode(lyrics_list, self.language)
		tokenized = self.tokenizer(
			phoneme_strings,
			padding=True,
			truncation=True,
			return_tensors="pt",
		)
		emb = self._token_embedding(tokenized["input_ids"])
		attention_mask = tokenized["attention_mask"].unsqueeze(-1).float()
		summed = (emb * attention_mask).sum(dim=1)
		denom = attention_mask.sum(dim=1).clamp_min(1.0)
		return summed / denom
