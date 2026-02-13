# SongSuro Scientific Overview

## 1. Problem Definition
SongSuro targets **lyrics-swap singing synthesis**:
- preserve source singer identity/timbre,
- preserve source melody and rhythmic feel,
- replace lexical content with rewritten target lyrics.

Formally, learn a conditional generator:
\[
\hat{y} = G(x_{src}, l_{src}, l_{tgt})
\]
where:
- \(x_{src}\): source singing audio,
- \(l_{src}\): source lyrics,
- \(l_{tgt}\): target lyrics,
- \(\hat{y}\): generated swapped-lyrics singing.

## 2. Current Implementation Architecture

### 2.1 Data path
- `AIHubDataset` provides self-reconstruction-compatible fields and lyrics-swap field aliases.
- `LyricsSwapPairDataset` provides true supervised source-target pair samples from JSONL manifests.
- `BaseDataLoader` pads temporal tensors and emits unified keys:
  - `source_mel_spectrogram`, `target_mel_spectrogram`
  - `source_lyrics`, `target_lyrics`

### 2.2 Condition encoder
`ConditionalEncoder` combines:
1. **Source timbre embedding** from source mel,
2. **Source lyric embedding** and **target lyric embedding**,
3. **Prosody projection** from source mel.

It outputs:
- sequence condition embedding for the denoiser,
- latent prior mean \(\mu\) and log-variance \(\log\sigma^2\).

### 2.3 Latent diffusion backbone
`Songsuro` operates in autoencoder latent space:
1. freeze pretrained autoencoder,
2. train denoiser + condition encoder,
3. diffuse/noise target latent and predict noise conditioned on source/target controls.

Registered diffusion buffers (`betas`, `alphas_cumprod`, etc.) ensure mathematically consistent device-safe sampling.

## 3. Training Objective Theory

### 3.1 Diffusion denoising loss
For timestep \(t\):
\[
\mathcal{L}_{diff} = \|\epsilon - \epsilon_\theta(z_t, t, c)\|_2^2
\]
- \(z_t\): noised latent,
- \(c\): condition embedding from source/target controls.

### 3.2 Prior regularization
Model predicts latent prior \((\mu, \log\sigma^2)\). Current objective combines:
- alignment to target latent summary,
- KL term toward standard Gaussian.

\[
\mathcal{L}_{prior} = \|\mu - \bar{z}_{target}\|_2^2 + \frac{1}{2}\left(e^{\log\sigma^2} + \mu^2 - 1 - \log\sigma^2\right)
\]

### 3.3 Total supervised objective
\[
\mathcal{L}_{total} = \mathcal{L}_{diff} + \lambda_{prior}\mathcal{L}_{prior}
\]

## 4. Preference Optimization Theory in SongSuro
`SongsuroPreferenceTrainer` implements a DPO-style objective requiring policy/reference log-prob interfaces.

For chosen/rejected outputs \((y^+, y^-)\):
\[
\mathcal{L}_{DPO} = -\log\sigma\left(\beta[(\log\pi_\theta(y^+|x)-\log\pi_\theta(y^-|x))-(\log\pi_{ref}(y^+|x)-\log\pi_{ref}(y^-|x))]\right)
\]

This improves preference alignment while constraining drift from reference behavior.

## 5. Reward System Theory
Current reward stack has component-level signals:
- lyric correctness (ASR CER-based),
- timbre similarity (MFCC embedding cosine),
- melody similarity (F0 cents DTW),
- rhythm alignment (IOI DTW),
- quality gates (confidence, clipping, optional thresholds).

Aggregate reward uses weighted sum with hard reject rules to reduce reward hacking.

## 6. What Was Corrected vs Earlier Implementation
- removed random placeholder conditional outputs,
- removed hardcoded device placements,
- replaced invalid prior cross-entropy usage with continuous prior objective,
- moved to explicit lyrics-swap conditioning interface,
- enforced diffusion schedule buffers for correct sampling math,
- upgraded preference training from score-margin heuristic to DPO-style logprob objective,
- tightened pair construction with confidence and margin filters.

## 7. Known Scientific Limits (Current Repo)
1. Timbre metric is still proxy-level compared with ECAPA-class speaker embeddings.
2. Rhythm/melody metrics are algorithmic heuristics, not perceptual metrics.
3. Offline preference quality depends on candidate diversity and reward calibration.
4. Full online diffusion RL is not yet implemented in the training CLI.

## 8. Next Scientific Upgrades
1. Swap timbre reward backend to ECAPA/WavLM speaker embeddings.
2. Add true ASR backend integration with confidence calibration.
3. Add objective listening tests (MUSHRA/ABX) for perceptual validation.
4. Integrate short-horizon online DDPO refinement after offline preference convergence.
