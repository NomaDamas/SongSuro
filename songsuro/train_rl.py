import json
from pathlib import Path
from typing import Any

import click


def _parse_scalar(value: str) -> Any:
	value = value.strip()
	if value.lower() in ("true", "false"):
		return value.lower() == "true"
	try:
		return int(value)
	except ValueError:
		pass
	try:
		return float(value)
	except ValueError:
		pass
	return value.strip("'\"")


def _fallback_yaml_parse(text: str) -> dict[str, Any]:
	"""
	Small fallback parser for simple nested maps used by rl.yaml.
	"""
	root: dict[str, Any] = {}
	stack: list[tuple[int, dict[str, Any]]] = [(0, root)]

	for raw_line in text.splitlines():
		if not raw_line.strip() or raw_line.strip().startswith("#"):
			continue

		indent = len(raw_line) - len(raw_line.lstrip(" "))
		key, _, value = raw_line.strip().partition(":")
		value = value.strip()

		while len(stack) > 1 and indent < stack[-1][0]:
			stack.pop()

		parent = stack[-1][1]
		if value == "":
			new_node: dict[str, Any] = {}
			parent[key] = new_node
			stack.append((indent + 2, new_node))
		else:
			parent[key] = _parse_scalar(value)

	return root


def load_rl_config(config_path: str) -> dict[str, Any]:
	path = Path(config_path)
	text = path.read_text(encoding="utf-8")
	try:
		import yaml  # type: ignore

		config = yaml.safe_load(text)
	except Exception:
		config = _fallback_yaml_parse(text)

	if not isinstance(config, dict):
		raise ValueError("RL config must parse as a dict")
	return config


def read_jsonl(path: str) -> list[dict]:
	records: list[dict] = []
	with Path(path).open("r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if line:
				records.append(json.loads(line))
	return records


def write_jsonl(path: str, records: list[dict]):
	output = Path(path)
	output.parent.mkdir(parents=True, exist_ok=True)
	with output.open("w", encoding="utf-8") as f:
		for record in records:
			f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _candidate_reward(candidate: dict) -> float:
	return float(candidate.get("reward", {}).get("aggregate", 0.0))


def _is_candidate_eligible(candidate: dict, min_asr_confidence: float) -> bool:
	if candidate.get("accepted", True) is False:
		return False
	return float(candidate.get("asr_confidence", 1.0)) >= min_asr_confidence


def build_preference_pairs(
	samples: list[dict],
	min_reward_margin: float = 0.15,
	min_asr_confidence: float = 0.8,
) -> list[dict]:
	pairs: list[dict] = []
	for sample in samples:
		raw_candidates = sample.get("candidates", [])
		candidates = [
			candidate
			for candidate in raw_candidates
			if _is_candidate_eligible(candidate, min_asr_confidence=min_asr_confidence)
		]
		if len(candidates) < 2:
			continue

		sorted_candidates = sorted(
			candidates,
			key=_candidate_reward,
			reverse=True,
		)
		chosen = sorted_candidates[0]
		rejected = sorted_candidates[-1]
		if chosen["audio_path"] == rejected["audio_path"]:
			continue
		reward_margin = _candidate_reward(chosen) - _candidate_reward(rejected)
		if reward_margin < min_reward_margin:
			continue

		pairs.append(
			{
				"source_audio_path": sample["source_audio_path"],
				"source_lyrics": sample["source_lyrics"],
				"target_lyrics": sample["target_lyrics"],
				"chosen_audio_path": chosen["audio_path"],
				"rejected_audio_path": rejected["audio_path"],
				"chosen_rewards": chosen.get("reward", {}),
				"rejected_rewards": rejected.get("reward", {}),
				"reward_margin": reward_margin,
				"chosen_asr_confidence": float(chosen.get("asr_confidence", 1.0)),
				"rejected_asr_confidence": float(rejected.get("asr_confidence", 1.0)),
			}
		)
	return pairs


@click.command()
@click.option(
	"--mode",
	type=click.Choice(["build-preferences", "train", "evaluate"]),
	required=True,
)
@click.option(
	"--config-path",
	type=click.Path(exists=True, dir_okay=False, file_okay=True),
	required=True,
)
@click.option("--input-path", type=click.Path(dir_okay=False, file_okay=True))
@click.option("--output-path", type=click.Path(dir_okay=False, file_okay=True))
@click.option("--min-reward-margin", type=float, default=0.15)
@click.option("--min-asr-confidence", type=float, default=0.8)
def main(
	mode: str,
	config_path: str,
	input_path: str | None,
	output_path: str | None,
	min_reward_margin: float,
	min_asr_confidence: float,
):
	config = load_rl_config(config_path)
	click.echo(f"Loaded RL config from {config_path}")

	if mode == "build-preferences":
		if input_path is None or output_path is None:
			raise click.UsageError(
				"build-preferences mode requires --input-path and --output-path"
			)
		samples = read_jsonl(input_path)
		pairs = build_preference_pairs(
			samples,
			min_reward_margin=min_reward_margin,
			min_asr_confidence=min_asr_confidence,
		)
		write_jsonl(output_path, pairs)
		click.echo(f"Built {len(pairs)} preference pairs at {output_path}")
		return

	if mode == "train":
		click.echo(
			"Training mode scaffold is ready. Wire your policy model and dataloaders using this config."
		)
		click.echo(f"Configured keys: {sorted(config.keys())}")
		return

	if mode == "evaluate":
		click.echo(
			"Evaluation mode scaffold is ready. Use songsuro.evaluation.lyrics_swap_benchmark."
		)
		click.echo(f"Configured keys: {sorted(config.keys())}")
		return


if __name__ == "__main__":
	main()
