# SongSuro Lyrics-Swap RL Design (2026-02-13)

## Summary
This design introduces an RL-oriented lyrics-swap training track for SongSuro using offline preference optimization as the primary method under limited paired data.

## Problem
Direct supervised training on (source audio, source lyrics, rewritten lyrics, target audio) is data-limited. We need a practical optimization strategy that can improve lyric substitution while preserving identity and musical structure.

## Chosen Method
- Base policy: pretrained singing synthesis/conversion backbone.
- Optimization family: offline preference optimization first.
- Optional extension: short online diffusion policy updates after offline plateau.

## Reward Design
- Lyric reward: ASR transcript CER against rewritten target.
- Timbre reward: speaker/timbre embedding similarity.
- Melody reward: F0 contour similarity.
- Rhythm reward: onset/rhythm alignment.
- Style-quality reward: audio cleanliness and style consistency.

Default aggregate weights:
- lyric: `0.50`
- timbre: `0.20`
- melody: `0.15`
- rhythm: `0.10`
- style_quality: `0.05`

Hard rejection thresholds:
- minimum ASR confidence
- maximum clipping ratio
- minimum audio quality score

## Data Flow
1. Rewrite lyrics with prompt-based rewriter.
2. Generate `K` candidates per sample from policy variants/seeds.
3. Compute rewards and apply quality filters.
4. Build preference pairs (chosen vs rejected).
5. Train policy with preference + KL + base loss.
6. Evaluate on fixed benchmark split.

## Interfaces Added
- `LyricsSwapPreferenceDataset` for JSONL pair data.
- `SongsuroPreferenceTrainer` for pairwise optimization.
- `evaluate_lyrics_swap_predictions` for benchmark aggregation.
- `train_rl.py` utility for config loading and pair building.

## Testing Strategy
- Unit tests for each reward component and aggregate gating.
- Unit tests for rewrite/candidate/filter pipeline modules.
- Dataset loading validation tests.
- Preference trainer scalar-loss smoke test.
- Benchmark and pair-building behavior tests.

## Assumptions
- English-first phase.
- 1–2 GPU resource target.
- little/no fully paired lyrics-swap target audio.
- prompt/API lyric rewriting is sufficient for phase 1.
