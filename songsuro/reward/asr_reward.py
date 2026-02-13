import re


def normalize_text_for_cer(text: str) -> str:
	text = text.lower()
	text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
	text = re.sub(r"\s+", " ", text).strip()
	return text


def levenshtein_distance(a: str, b: str) -> int:
	if a == b:
		return 0
	if len(a) == 0:
		return len(b)
	if len(b) == 0:
		return len(a)

	prev = list(range(len(b) + 1))
	for i, ca in enumerate(a, start=1):
		current = [i]
		for j, cb in enumerate(b, start=1):
			insert_cost = current[j - 1] + 1
			delete_cost = prev[j] + 1
			replace_cost = prev[j - 1] + (0 if ca == cb else 1)
			current.append(min(insert_cost, delete_cost, replace_cost))
		prev = current
	return prev[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
	ref = normalize_text_for_cer(reference)
	hyp = normalize_text_for_cer(hypothesis)

	if not ref and not hyp:
		return 0.0
	if not ref:
		return 1.0

	distance = levenshtein_distance(ref, hyp)
	return distance / max(len(ref), 1)


class ASRLyricReward:
	def __init__(self, min_confidence: float = 0.0):
		self.min_confidence = min_confidence

	def compute(
		self, target_lyrics: str, transcript: str, confidence: float = 1.0
	) -> float:
		if confidence < self.min_confidence:
			return 0.0
		cer = character_error_rate(target_lyrics, transcript)
		return max(0.0, 1.0 - cer)
