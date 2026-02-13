import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class RewriteRequest:
	source_lyrics: str
	target_theme: str
	language: str = "en"


def _count_syllables_en(line: str) -> int:
	# Heuristic syllable approximation for prompt constraints.
	words = re.findall(r"[a-zA-Z]+", line.lower())
	if not words:
		return 0
	total = 0
	for word in words:
		groups = re.findall(r"[aeiouy]+", word)
		count = max(1, len(groups))
		if word.endswith("e") and count > 1:
			count -= 1
		total += count
	return total


def _count_syllables(line: str, language: str) -> int:
	if language.lower().startswith("en"):
		return _count_syllables_en(line)
	# Fallback for non-English: use character-group count proxy.
	tokens = re.findall(r"\S+", line)
	return len(tokens)


def _line_constraints(source_lyrics: str, language: str) -> str:
	lines = [line.strip() for line in source_lyrics.splitlines()]
	lines = [line for line in lines if line]
	if not lines:
		return "line 1: ~8 syllables"
	constraint_lines = []
	for i, line in enumerate(lines, start=1):
		constraint_lines.append(
			f"line {i}: target approximately {_count_syllables(line, language)} syllables"
		)
	return "\n".join(constraint_lines)


class PromptLyricRewriter:
	"""
	Prompt-only lyric rewriter with explicit line-level rhythm constraints.
	Caller provides the LLM callable.
	"""

	def __init__(self, llm_client: Callable[[str], str]):
		self.llm_client = llm_client

	def build_prompt(self, request: RewriteRequest) -> str:
		return (
			"You are a lyrics rewriter for singing voice synthesis.\n"
			f"Language: {request.language}\n"
			f"Target theme: {request.target_theme}\n"
			"Constraints:\n"
			"- Preserve rhythm and syllable pacing.\n"
			"- Keep line structure close to the original.\n"
			"- Rewrite semantics to match target theme.\n"
			"- Return only rewritten lyrics.\n\n"
			"Syllable constraints by line:\n"
			f"{_line_constraints(request.source_lyrics, request.language)}\n\n"
			"Original lyrics:\n"
			f"{request.source_lyrics}\n"
		)

	def rewrite(self, request: RewriteRequest) -> str:
		prompt = self.build_prompt(request)
		rewritten = self.llm_client(prompt).strip()
		if not rewritten:
			return request.source_lyrics
		return rewritten
