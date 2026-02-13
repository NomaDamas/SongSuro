from pathlib import Path
from typing import Union

import pytorch_lightning as pl

from songsuro.data.dataset.aihub import AIHubDataset
from songsuro.data.dataset.lyrics_swap_pair import LyricsSwapPairDataset
from songsuro.data.loader.base import BaseDataLoader


class SongsuroDataModule(pl.LightningDataModule):
	def __init__(
		self,
		train_root_dir: Union[str, Path],
		val_root_dir: Union[str, Path],
		batch_size: int,
		num_workers: int,
		dataset_type: str = "aihub",
	):
		super().__init__()
		self.batch_size = batch_size
		self.num_workers = num_workers
		self.train_root_dir = train_root_dir
		self.val_root_dir = val_root_dir
		self.dataset_type = dataset_type

	def setup(self, stage):
		if stage == "fit":
			if self.dataset_type == "aihub":
				self.train_dataset = AIHubDataset(self.train_root_dir)
				self.val_dataset = AIHubDataset(self.val_root_dir)
			elif self.dataset_type == "pair":
				self.train_dataset = LyricsSwapPairDataset(self.train_root_dir)
				self.val_dataset = LyricsSwapPairDataset(self.val_root_dir)
			else:
				raise ValueError(f"Unsupported dataset_type: {self.dataset_type}")
		if stage == "test":
			# TODO: Implement this with our own test dataset at Feature/#49
			raise NotImplementedError

	def train_dataloader(self):
		return BaseDataLoader(
			self.train_dataset,
			batch_size=self.batch_size,
			num_workers=self.num_workers,
			shuffle=True,
		)

	def val_dataloader(self):
		return BaseDataLoader(
			self.val_dataset,
			batch_size=self.batch_size,
			num_workers=self.num_workers,
			shuffle=False,
		)

	def test_dataloader(self):
		# TODO: Implement this with our own test dataset at Feature/#49
		raise NotImplementedError
