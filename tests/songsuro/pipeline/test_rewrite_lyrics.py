from songsuro.pipeline.rewrite_lyrics import PromptLyricRewriter, RewriteRequest


class StubLLMClient:
	def __init__(self, response):
		self.response = response
		self.last_prompt = None

	def __call__(self, prompt: str) -> str:
		self.last_prompt = prompt
		return self.response


def test_build_prompt_includes_line_syllable_constraints():
	client = StubLLMClient("rewritten")
	rewriter = PromptLyricRewriter(client)
	request = RewriteRequest(
		source_lyrics="summer light\nfeels right tonight",
		target_theme="winter",
		language="en",
	)
	prompt = rewriter.build_prompt(request)
	assert "Syllable constraints by line" in prompt
	assert "line 1:" in prompt
	assert "line 2:" in prompt


def test_rewrite_uses_llm_output_and_strips_whitespace():
	client = StubLLMClient("  new lyrics  ")
	rewriter = PromptLyricRewriter(client)
	result = rewriter.rewrite(
		RewriteRequest(source_lyrics="old", target_theme="new", language="en")
	)
	assert result == "new lyrics"


def test_rewrite_falls_back_to_source_on_blank_output():
	client = StubLLMClient("   ")
	rewriter = PromptLyricRewriter(client)
	request = RewriteRequest(source_lyrics="keep this", target_theme="x", language="en")
	assert rewriter.rewrite(request) == "keep this"
