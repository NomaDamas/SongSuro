import torch


def _inter_onset_intervals(onsets: torch.Tensor) -> torch.Tensor:
	onsets = onsets.float().reshape(-1)
	if onsets.numel() < 2:
		return torch.tensor([], dtype=torch.float32)
	return torch.diff(onsets)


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


class RhythmAlignmentReward:
	def __init__(self, max_offset: float = 0.2):
		self.max_offset = max_offset

	def compute(
		self, reference_onsets: torch.Tensor, generated_onsets: torch.Tensor
	) -> float:
		ref_ioi = _inter_onset_intervals(reference_onsets)
		gen_ioi = _inter_onset_intervals(generated_onsets)

		if ref_ioi.numel() == 0 or gen_ioi.numel() == 0:
			return 0.0

		total_offset, path_len = _dtw_cost(ref_ioi, gen_ioi)
		mean_offset = total_offset / max(path_len, 1)
		score = 1.0 - (mean_offset / max(self.max_offset, 1e-6))
		return float(max(0.0, min(1.0, score)))
