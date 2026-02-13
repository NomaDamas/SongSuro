import json

from songsuro.data.dataset.lyrics_swap_preference import LyricsSwapPreferenceDataset


def test_preference_dataset_loads_jsonl(tmp_path):
	data_file = tmp_path / "prefs.jsonl"
	record = {
		"source_audio_path": "/tmp/source.wav",
		"source_lyrics": "old",
		"target_lyrics": "new",
		"chosen_audio_path": "/tmp/chosen.wav",
		"rejected_audio_path": "/tmp/rejected.wav",
		"chosen_rewards": {"aggregate": 0.9},
		"rejected_rewards": {"aggregate": 0.1},
	}
	data_file.write_text(json.dumps(record) + "\n")

	dataset = LyricsSwapPreferenceDataset(str(data_file))
	assert len(dataset) == 1
	item = dataset[0]
	assert item["target_lyrics"] == "new"
	assert item["chosen_rewards"]["aggregate"] > item["rejected_rewards"]["aggregate"]
