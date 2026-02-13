# SongSuro Training Guideline (Lyrics-Swap)

## 1. Objective
SongSuro learns conditional singing generation for lyrics-swap:
- Inputs: `source_audio`, `source_lyrics`, `target_lyrics`
- Output: singing that preserves source timbre/prosody while replacing lexical content with target lyrics.

## 2. Data Requirements
Use one of two datasets:
- `AIHubDataset` (self-reconstruction fallback): good for stabilizing acoustics and denoiser behavior.
- `LyricsSwapPairDataset` (manifest JSONL): required for real lyrics-swap supervision.

### 2.1 Paired manifest schema (`dataset_type=pair`)
Each JSONL row:
```json
{
  "source_audio_path": "...",
  "target_audio_path": "...",
  "source_lyrics": "...",
  "target_lyrics": "..."
}
```

### 2.2 Data quality checks
Before training:
1. Match sample rates between source and target clips.
2. Remove clipped or near-silent clips.
3. Verify lyric text normalization (unicode + whitespace).
4. Keep singer-disjoint train/val/test split.

## 3. Model Components in This Repository
- `songsuro/models.py`: conditional latent diffusion training loop.
- `songsuro/condition/model.py`: deterministic condition encoder with source/target lyric delta + source mel timbre/prosody.
- `songsuro/train.py`: supervised diffusion training entrypoint (`dataset_type` supports `aihub` and `pair`).
- `songsuro/models_rl.py`: DPO-style preference trainer.
- `songsuro/train_rl.py`: preference pair construction and RL utility CLI.
- `songsuro/reward/*`: lyric/timbre/melody/rhythm reward functions.

## 4. Recommended Training Stages

### Stage A: Supervised stabilization
Goal: stable conditional denoising and prior learning.

Run:
```bash
uv run python -m songsuro.train \
  --train_root_dir <train_manifest_or_root> \
  --val_root_dir <val_manifest_or_root> \
  --dataset_type pair \
  --batch_size 16 \
  --num_workers 6 \
  --autoencoder_checkpoint_path <autoencoder.pt> \
  --checkpoint_path <songsuro_ckpt_dir>
```

Monitor:
- `train_diffusion_loss`
- `train_prior_loss`
- `val_loss`

Exit criteria:
- `val_loss` plateaus and generated samples remain intelligible.

### Stage B: Offline preference optimization (DPO)
Goal: improve lyrics correctness without collapsing timbre/melody/rhythm.

1. Generate multiple candidates per sample.
2. Score with reward stack.
3. Build preference pairs with margin and confidence filtering.

Pair building:
```bash
uv run python -m songsuro.train_rl \
  --mode build-preferences \
  --config-path songsuro/config/rl.yaml \
  --input-path <candidates.jsonl> \
  --output-path <pairs.jsonl> \
  --min-reward-margin 0.15 \
  --min-asr-confidence 0.80
```

Train with `SongsuroPreferenceTrainer` using policy/reference models implementing `preference_logprob`.

### Stage C: Optional online refinement
If offline DPO saturates:
- run short diffusion-policy updates with conservative KL constraints,
- keep strict guardrails on identity/melody/rhythm metrics.

## 5. Reward and Filtering Policy
Aggregate score uses weighted components (default in `songsuro/config/rl.yaml`):
- lyric: 0.50
- timbre: 0.20
- melody: 0.15
- rhythm: 0.10
- style_quality: 0.05

Hard rejection thresholds:
- minimum ASR confidence
- maximum clipping ratio
- minimum timbre/melody/rhythm guardrails

## 6. Acceptance Gates (Must pass together)
Promote a checkpoint only when all pass on fixed holdout:
1. lyric CER improvement meets target.
2. timbre similarity does not regress beyond tolerance.
3. melody and rhythm guardrails hold.
4. invalid-audio rate is below threshold.

## 7. Common Failure Modes and Actions
- Lyric improves, voice identity degrades:
  - raise timbre threshold and weight; tighten pair filtering.
- Melody drift increases:
  - increase melody/rhythm guardrails and reject low-alignment samples.
- Reward hacking:
  - require component-level minimums, not just aggregate score.
- Overfitting to synthetic pairs:
  - refresh candidate pool and keep real validation set untouched.

## 8. Reproducibility Checklist
- Fix random seeds for pair generation and training.
- Version the pair JSONL, reward config, and model checkpoints together.
- Log exact git commit and `songsuro/config/rl.yaml` snapshot per run.
