import numpy as np
import torch
import torch.nn.functional as F
import pytorch_lightning as pl

from songsuro.autoencoder.models import Autoencoder
from songsuro.condition.model import ConditionalEncoder
from songsuro.diffusion.model import Denoiser


class Songsuro(pl.LightningModule):
	def __init__(
		self,
		latent_dim: int,
		condition_dim: int,
		autoencoder_checkpoint_path: str,
		noise_schedule=np.linspace(1e-4, 0.05, 50),
		optimizer_betas=(0.8, 0.99),
		prior_lambda: float = 0.5,
		learning_rate: float = 2e-4,
	):
		super().__init__()
		self.optimizer_betas = optimizer_betas
		self.prior_lambda = prior_lambda
		self.learning_rate = learning_rate

		self.autoencoder = Autoencoder()
		state = torch.load(
			autoencoder_checkpoint_path, map_location="cpu", weights_only=True
		)
		self.autoencoder.load_state_dict(state)
		self.autoencoder.eval()
		for param in self.autoencoder.parameters():
			param.requires_grad = False

		self.conditional_encoder = ConditionalEncoder(
			hidden_size=condition_dim,
			prior_output_dim=latent_dim,
		)
		self.denoiser = Denoiser(
			noise_schedule_length=len(noise_schedule),
			channel_size=latent_dim,
			condition_embedding_dim=condition_dim,
		)

		betas = torch.tensor(noise_schedule, dtype=torch.float32)
		alphas = 1.0 - betas
		alphas_cumprod = torch.cumprod(alphas, dim=0)
		alphas_cumprod_prev = torch.cat(
			[torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0
		)
		posterior_variance = (
			betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
		)

		self.register_buffer("betas", betas)
		self.register_buffer("alphas", alphas)
		self.register_buffer("alphas_cumprod", alphas_cumprod)
		self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
		self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
		self.register_buffer(
			"sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
		)
		self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
		self.register_buffer(
			"posterior_variance", torch.clamp(posterior_variance, min=1e-20)
		)

	def _extract(
		self, buffer: torch.Tensor, timesteps: torch.Tensor, like: torch.Tensor
	):
		values = buffer.gather(0, timesteps)
		return values.reshape(-1, 1, 1).type_as(like)

	@staticmethod
	def _normalize_lyrics(lyrics) -> list[str]:
		if isinstance(lyrics, list):
			return lyrics
		if isinstance(lyrics, tuple):
			return list(lyrics)
		raise TypeError("lyrics should be a list[str] or tuple[str, ...]")

	def _unpack_batch(self, batch: dict):
		source_mel = batch["source_mel_spectrogram"]
		target_mel = batch["target_mel_spectrogram"]
		source_lyrics = self._normalize_lyrics(batch["source_lyrics"])
		target_lyrics = self._normalize_lyrics(batch["target_lyrics"])
		return source_mel, target_mel, source_lyrics, target_lyrics

	def _q_sample(
		self, x_start: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor
	) -> torch.Tensor:
		sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, timesteps, x_start)
		sqrt_one_minus = self._extract(
			self.sqrt_one_minus_alphas_cumprod, timesteps, x_start
		)
		return sqrt_alpha * x_start + sqrt_one_minus * noise

	def _prior_regularization(
		self,
		prior_mu: torch.Tensor,
		prior_logvar: torch.Tensor,
		target_latent: torch.Tensor,
	):
		target_summary = target_latent.mean(dim=-1).detach()
		align_loss = F.mse_loss(prior_mu, target_summary)
		kl = 0.5 * torch.mean(
			torch.exp(prior_logvar) + prior_mu.pow(2) - 1.0 - prior_logvar
		)
		return align_loss + kl

	def training_step(self, batch, batch_idx):
		source_mel, target_mel, source_lyrics, target_lyrics = self._unpack_batch(batch)

		with torch.no_grad():
			target_latent = self.autoencoder.encode(target_mel)

		condition_embedding, prior_mu, prior_logvar = self.conditional_encoder(
			source_lyrics=source_lyrics,
			target_lyrics=target_lyrics,
			source_mel=source_mel,
		)

		batch_size = target_latent.shape[0]
		timesteps = torch.randint(
			0, self.betas.shape[0], (batch_size,), device=target_latent.device
		)
		noise = torch.randn_like(target_latent)
		noisy_latent = self._q_sample(target_latent, timesteps, noise)
		pred_noise = self.denoiser(noisy_latent, timesteps, condition_embedding)

		diffusion_loss = F.mse_loss(pred_noise, noise)
		prior_loss = self._prior_regularization(prior_mu, prior_logvar, target_latent)
		total_loss = diffusion_loss + (self.prior_lambda * prior_loss)

		self.log("train_loss", total_loss, on_step=True, prog_bar=True, logger=True)
		self.log("train_diffusion_loss", diffusion_loss, on_step=True, logger=True)
		self.log("train_prior_loss", prior_loss, on_step=True, logger=True)
		return total_loss

	def configure_optimizers(self):
		return torch.optim.AdamW(
			list(self.conditional_encoder.parameters())
			+ list(self.denoiser.parameters()),
			lr=self.learning_rate,
			betas=self.optimizer_betas,
			weight_decay=0.01,
		)

	def _generate_latent(
		self,
		source_mel: torch.Tensor,
		source_lyrics: list[str],
		target_lyrics: list[str],
	):
		with torch.no_grad():
			reference_latent = self.autoencoder.encode(source_mel)

		condition_embedding, prior_mu, _ = self.conditional_encoder(
			source_lyrics=source_lyrics,
			target_lyrics=target_lyrics,
			source_mel=source_mel,
		)
		x = torch.randn_like(reference_latent) + prior_mu.unsqueeze(-1)

		for step in range(self.betas.shape[0] - 1, -1, -1):
			timesteps = torch.full(
				(x.shape[0],),
				step,
				device=x.device,
				dtype=torch.long,
			)
			beta_t = self._extract(self.betas, timesteps, x)
			sqrt_recip_alpha_t = self._extract(self.sqrt_recip_alphas, timesteps, x)
			sqrt_one_minus_alpha_cumprod_t = self._extract(
				self.sqrt_one_minus_alphas_cumprod, timesteps, x
			)

			pred_noise = self.denoiser(x, timesteps, condition_embedding)
			model_mean = sqrt_recip_alpha_t * (
				x - (beta_t / sqrt_one_minus_alpha_cumprod_t) * pred_noise
			)

			if step > 0:
				posterior_var_t = self._extract(self.posterior_variance, timesteps, x)
				x = model_mean + torch.sqrt(posterior_var_t) * torch.randn_like(x)
			else:
				x = model_mean
		return x

	def validation_step(self, batch, batch_idx):
		source_mel, target_mel, source_lyrics, target_lyrics = self._unpack_batch(batch)
		with torch.no_grad():
			target_latent = self.autoencoder.encode(target_mel)
			pred_latent = self._generate_latent(
				source_mel, source_lyrics, target_lyrics
			)
			val_loss = F.l1_loss(pred_latent, target_latent)
		self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True)
		return {"loss": val_loss, "pred_latent": pred_latent}

	def test_step(self, batch, batch_idx):
		return self.validation_step(batch, batch_idx)

	def sample(
		self,
		source_mel: torch.Tensor,
		source_lyrics: list[str],
		target_lyrics: list[str],
	):
		with torch.no_grad():
			pred_latent = self._generate_latent(
				source_mel, source_lyrics, target_lyrics
			)
			decoded = self.autoencoder.decode(pred_latent).squeeze(1)
			return decoded

	def forward(self, batch):
		source_mel, _, source_lyrics, target_lyrics = self._unpack_batch(batch)
		with torch.no_grad():
			pred_audio = self.sample(source_mel, source_lyrics, target_lyrics)
		return {"pred": pred_audio}
