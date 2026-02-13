import torch
import torch.nn.functional as F
from torch import nn
import pytorch_lightning as pl


class SongsuroPreferenceTrainer(pl.LightningModule):
	"""
	DPO-style preference trainer.
	Policy and reference models must implement:
		`preference_logprob(context, sample) -> Tensor[B]`
	"""

	def __init__(
		self,
		policy_model: nn.Module,
		reference_model: nn.Module,
		lr: float = 2e-4,
		beta: float = 0.1,
		supervised_weight: float = 0.0,
		optimizer_betas=(0.9, 0.999),
	):
		super().__init__()
		self.policy_model = policy_model
		self.reference_model = reference_model
		self.lr = lr
		self.beta = beta
		self.supervised_weight = supervised_weight
		self.optimizer_betas = optimizer_betas

	def _extract_logprob(
		self, model: nn.Module, context: torch.Tensor, sample: torch.Tensor
	):
		if not hasattr(model, "preference_logprob"):
			raise AttributeError(
				f"{model.__class__.__name__} must implement `preference_logprob` for DPO training."
			)
		logprob = model.preference_logprob(context, sample)
		if not isinstance(logprob, torch.Tensor):
			logprob = torch.tensor(logprob, dtype=torch.float32, device=context.device)
		if logprob.ndim > 1:
			logprob = logprob.squeeze(-1)
		return logprob

	def _dpo_loss(self, batch: dict):
		context = batch["context"]
		chosen = batch["chosen"]
		rejected = batch["rejected"]

		policy_chosen = self._extract_logprob(self.policy_model, context, chosen)
		policy_rejected = self._extract_logprob(self.policy_model, context, rejected)
		with torch.no_grad():
			ref_chosen = self._extract_logprob(self.reference_model, context, chosen)
			ref_rejected = self._extract_logprob(
				self.reference_model, context, rejected
			)

		policy_margin = policy_chosen - policy_rejected
		reference_margin = ref_chosen - ref_rejected
		logit = self.beta * (policy_margin - reference_margin)
		return -F.logsigmoid(logit).mean()

	def _supervised_loss(self, batch: dict):
		if self.supervised_weight <= 0.0:
			return torch.tensor(0.0, device=self.device)
		if hasattr(self.policy_model, "diffusion_loss"):
			return self.policy_model.diffusion_loss(batch)
		return torch.tensor(0.0, device=self.device)

	def _compute_loss(self, batch: dict):
		dpo_loss = self._dpo_loss(batch)
		supervised_loss = self._supervised_loss(batch)
		total = dpo_loss + (self.supervised_weight * supervised_loss)
		return total, dpo_loss, supervised_loss

	def training_step(self, batch, batch_idx):
		total_loss, dpo_loss, supervised_loss = self._compute_loss(batch)
		self.log("train_loss", total_loss, on_step=True, prog_bar=True, logger=True)
		self.log("train_dpo_loss", dpo_loss, on_step=True, logger=True)
		self.log("train_supervised_loss", supervised_loss, on_step=True, logger=True)
		return total_loss

	def validation_step(self, batch, batch_idx):
		total_loss, dpo_loss, supervised_loss = self._compute_loss(batch)
		self.log("val_loss", total_loss, on_epoch=True, prog_bar=True)
		self.log("val_dpo_loss", dpo_loss, on_epoch=True)
		self.log("val_supervised_loss", supervised_loss, on_epoch=True)
		return total_loss

	def configure_optimizers(self):
		return torch.optim.AdamW(
			self.policy_model.parameters(),
			lr=self.lr,
			betas=self.optimizer_betas,
			weight_decay=0.01,
		)
