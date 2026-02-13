import json
from pathlib import Path

import torchaudio
from torch.utils.data import Dataset

from songsuro.condition.encoder.melodyU import preprocess_f0


class LyricsSwapPairDataset(Dataset):
	"""
	Manifest-based paired dataset for lyrics-swap supervision.
	Expected JSONL fields per line:
	- source_audio_path
	- target_audio_path
	- source_lyrics
	- target_lyrics
	"""

	def __init__(self, manifest_path: str):
		self.manifest_path = Path(manifest_path)
		if not self.manifest_path.exists():
			raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
		self.records = self._load_records(self.manifest_path)

	@staticmethod
	def _load_records(path: Path) -> list[dict]:
		records: list[dict] = []
		with path.open("r", encoding="utf-8") as f:
			for line in f:
				line = line.strip()
				if line:
					records.append(json.loads(line))
		return records

	def __len__(self):
		return len(self.records)

	@staticmethod
	def _mel(audio, sample_rate):
		transform = torchaudio.transforms.MelSpectrogram(
			sample_rate=sample_rate,
			n_fft=2048,
			hop_length=1024,
			f_max=8000,
		)
		return transform(audio)

	def __getitem__(self, idx):
		record = self.records[idx]
		source_audio, source_sr = torchaudio.load(record["source_audio_path"])
		target_audio, target_sr = torchaudio.load(record["target_audio_path"])
		if source_sr != target_sr:
			raise ValueError(
				"Source and target sample rates must match for paired training"
			)

		source_mel = self._mel(source_audio, source_sr)
		target_mel = self._mel(target_audio, source_sr)
		source_f0 = preprocess_f0(source_audio, source_sr)
		target_f0 = preprocess_f0(target_audio, source_sr)

		return {
			"audio": target_audio,
			"source_audio": source_audio,
			"target_audio": target_audio,
			"sample_rate": source_sr,
			"mel_spectrogram": target_mel,
			"source_mel_spectrogram": source_mel,
			"target_mel_spectrogram": target_mel,
			"lyrics": record["target_lyrics"],
			"source_lyrics": record["source_lyrics"],
			"target_lyrics": record["target_lyrics"],
			"f0": target_f0,
			"source_f0": source_f0,
			"target_f0": target_f0,
			"source_audio_filepath": record["source_audio_path"],
			"target_audio_filepath": record["target_audio_path"],
		}
