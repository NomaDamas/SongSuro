import json
from pathlib import Path

from torch.utils.data import Dataset


REQUIRED_FIELDS = (
	"source_audio_path",
	"source_lyrics",
	"target_lyrics",
	"chosen_audio_path",
	"rejected_audio_path",
	"chosen_rewards",
	"rejected_rewards",
)


class LyricsSwapPreferenceDataset(Dataset):
	"""
	JSONL-backed dataset for offline preference optimization.
	Each line should contain one preference pair.
	"""

	def __init__(self, jsonl_path: str):
		self.jsonl_path = Path(jsonl_path)
		if not self.jsonl_path.exists():
			raise FileNotFoundError(f"Preference dataset not found: {self.jsonl_path}")
		self.records = self._load_records(self.jsonl_path)

	@staticmethod
	def _load_records(path: Path) -> list[dict]:
		records: list[dict] = []
		with path.open("r", encoding="utf-8") as f:
			for line_idx, line in enumerate(f, start=1):
				line = line.strip()
				if not line:
					continue
				record = json.loads(line)
				missing = [field for field in REQUIRED_FIELDS if field not in record]
				if missing:
					raise ValueError(
						f"Missing required fields in {path}:{line_idx}: {missing}"
					)
				records.append(record)
		return records

	def __len__(self):
		return len(self.records)

	def __getitem__(self, idx):
		return self.records[idx]
