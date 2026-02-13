import math

import torch


def _to_cents(f0: torch.Tensor) -> torch.Tensor:
	clamped = torch.clamp(f0.float(), min=1e-6)
	return 1200.0 * torch.log2(clamped / 55.0)


def _dtw_cost(a: torch.Tensor, b: torch.Tensor) -> tuple[float, int]:
	n, m = a.numel(), b.numel()
	dp = torch.full((n + 1, m + 1), float("inf"), dtype=torch.float32)
	dp[0, 0] = 0.0
	for i in range(1, n + 1):
		for j in range(1, m + 1):
			cost = torch.abs(a[i - 1] - b[j - 1])
			dp[i, j] = cost + torch.min(
				torch.stack([dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1]])
			)
	return float(dp[n, m]), (n + m)


def cents_rmse(reference_f0: torch.Tensor, generated_f0: torch.Tensor) -> float:
	ref = reference_f0.float().reshape(-1)
	gen = generated_f0.float().reshape(-1)
	ref = ref[ref > 0]
	gen = gen[gen > 0]

	if ref.numel() == 0 or gen.numel() == 0:
		return math.inf

	ref_cents = _to_cents(ref)
	gen_cents = _to_cents(gen)
	dtw_total, path_len = _dtw_cost(ref_cents, gen_cents)
	return math.sqrt(dtw_total / max(path_len, 1))


class MelodySimilarityReward:
	def __init__(self, max_cents_rmse: float = 300.0):
		self.max_cents_rmse = max_cents_rmse

	def compute(self, reference_f0: torch.Tensor, generated_f0: torch.Tensor) -> float:
		rmse = cents_rmse(reference_f0, generated_f0)
		if not math.isfinite(rmse):
			return 0.0
		score = math.exp(-rmse / max(self.max_cents_rmse, 1e-6))
		return float(max(0.0, min(1.0, score)))
