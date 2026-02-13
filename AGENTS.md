# SongSuro Agent Context

## Mission
SongSuro builds a singing voice synthesis system for lyrics-swap: given source singing audio, source lyrics, and rewritten lyrics, generate new singing that preserves singer identity (timbre), melody, rhythm, and style while replacing only lyrics.

## Current Product Direction
- Start from a pretrained singing backbone for stable generation quality.
- Prioritize lyric correctness first, then preserve voice/melody/rhythm through guardrail rewards.
- Use offline preference optimization first (pairwise chosen vs rejected candidates), with optional light online RL later.
- Phase 1 rewriter is prompt/API based; no dedicated lyric-LLM fine-tuning yet.

## Pipeline Summary
1. Build lyrics rewrite requests from source lyrics with line-level syllable constraints.
2. Generate multiple candidate audios per request from policy checkpoints/seeds.
3. Score each candidate with multi-objective reward:
   - Lyric accuracy (ASR CER-based)
   - Timbre similarity (embedding cosine)
   - Melody similarity (F0 contour DTW)
   - Rhythm alignment (onset interval DTW)
   - Style/audio quality
4. Filter low-quality candidates with hard thresholds + pair margin checks.
5. Build preference pairs (best vs worst candidate).
6. Train policy with DPO-style preference objective (policy/reference logprob margins).

## Repository Modules (RL Track)
- `songsuro/pipeline/*`: rewrite, candidate generation, quality filters.
- `songsuro/reward/*`: reward components and aggregation.
- `songsuro/data/dataset/lyrics_swap_preference.py`: offline preference JSONL dataset.
- `songsuro/data/dataset/lyrics_swap_pair.py`: paired lyrics-swap supervised dataset.
- `songsuro/models_rl.py`: preference trainer wrapper.
- `songsuro/train_rl.py`: RL data/preference CLI scaffolding.
- `songsuro/evaluation/lyrics_swap_benchmark.py`: benchmark aggregation.
- `songsuro/config/rl.yaml`: default RL settings.

## Guardrails
- Do not claim improvement on one metric while regressing heavily on timbre/melody/rhythm.
- Keep fixed held-out evaluation set separate from generated preference pool.
- Track every reward component and rejection reason in experiment logs.
- Keep data usage policy explicit for each run.
