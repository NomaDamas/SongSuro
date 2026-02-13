# Voice AI Research References for SongSuro

This document lists papers most relevant to lyrics-swap singing synthesis and preference optimization.

## 1. Core Singing / Speech Generation

### DiffSinger (Diffusion Acoustic Model for Singing Voice Synthesis)
- Link: https://arxiv.org/abs/2105.02446
- Problem: robust SVS with better expressiveness than autoregressive acoustic models.
- Method outline: diffusion-based acoustic generation conditioned on text/musical features.
- Relevance to SongSuro: supports diffusion denoising design and iterative refinement behavior.

### VITS (Conditional VAE + GAN End-to-End TTS)
- Link: https://arxiv.org/abs/2106.06103
- Problem: high-quality end-to-end waveform generation.
- Method outline: stochastic duration modeling + adversarial waveform training.
- Relevance: useful for understanding duration/prosody control and waveform realism tradeoffs.

### TCSinger (EMNLP 2024)
- Link: https://aclanthology.org/2024.emnlp-main.117/
- Problem: controllable singing style and timbre generalization.
- Method outline: timbre/style decomposition with robust conditioning structures.
- Relevance: motivates SongSuro condition encoder separation of timbre/prosody and lexical control.

## 2. Preference Optimization / RL for Generative Models

### DPO (Direct Preference Optimization)
- Link: https://arxiv.org/abs/2305.18290
- Problem: align generative models with pairwise preferences without PPO complexity.
- Method outline: closed-form classification-style objective over chosen/rejected pairs relative to reference policy.
- Relevance: basis for SongSuro offline preference trainer design.

### DDPO (Training Diffusion Models with RL)
- Link: https://arxiv.org/abs/2305.13301
- Problem: optimize diffusion policies with downstream reward signals.
- Method outline: policy-gradient-style optimization in diffusion trajectory space.
- Relevance: candidate Stage C method when offline preference training plateaus.

### SimPO
- Link: https://arxiv.org/abs/2405.14734
- Problem: simplify preference optimization objectives while keeping strong alignment behavior.
- Method outline: reference-light pairwise objective with margin-oriented optimization.
- Relevance: useful alternative if strict DPO reference behavior is too restrictive.

### ORPO
- Link: https://arxiv.org/abs/2403.07691
- Problem: unify supervised objective and preference objective in one-stage optimization.
- Method outline: odds-ratio based preference regularization mixed with standard likelihood training.
- Relevance: useful for limited-data regime combining SFT + preference learning.

## 3. Reward / Evaluation Backbones

### Whisper
- Link: https://arxiv.org/abs/2212.04356
- Problem: robust multilingual ASR under weak supervision.
- Method outline: large-scale weakly supervised encoder-decoder speech recognition.
- Relevance: lyric correctness reward and confidence gating.

### ECAPA-TDNN
- Link: https://arxiv.org/abs/2005.07143
- Problem: speaker verification with strong channel attention and aggregation.
- Method outline: TDNN with emphasized channel attention and attentive statistics pooling.
- Relevance: timbre/singer-identity similarity metric.

### CREPE
- Link: https://arxiv.org/abs/1802.06182
- Problem: accurate pitch estimation from raw audio.
- Method outline: convolutional pitch predictor with robust F0 behavior.
- Relevance: melody reward (pitch contour similarity).

### DNSMOS P.835
- Link: https://arxiv.org/abs/2110.01763
- Problem: non-intrusive speech quality prediction.
- Method outline: neural model estimating perceptual quality dimensions without clean reference.
- Relevance: style/quality guardrail for candidate filtering.

### Fréchet Audio Distance (FAD)
- Link: https://arxiv.org/abs/1812.08466
- Problem: evaluate distributional quality of generated audio.
- Method outline: Fréchet distance in learned audio embedding space.
- Relevance: run-level regression metric for generation quality drift.

## 4. Representation Learning Useful for Reward/Conditioning

### HuBERT
- Link: https://arxiv.org/abs/2106.07447
- Problem: self-supervised speech representation learning.
- Method outline: masked prediction on clustered pseudo-labels.
- Relevance: robust speech embeddings for auxiliary reward modeling.

### WavLM
- Link: https://arxiv.org/abs/2110.13900
- Problem: full-stack speech representations robust to noise and speaker variation.
- Method outline: masked speech pretraining with denoising and gated relative position bias.
- Relevance: stronger embedding backbone option for identity/style rewards.

## 5. How These Papers Map to SongSuro Decisions
- DiffSinger/TCSinger justify conditional diffusion architecture and disentangled control.
- DPO/SimPO/ORPO justify offline preference training in low-paired-data settings.
- DDPO provides a principled online refinement path for diffusion models.
- Whisper/ECAPA/CREPE/DNSMOS/FAD define practical reward and evaluation stack.
