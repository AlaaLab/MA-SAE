"""Per-modality input centering, fitted once on the training shards."""

import torch

_TEXT, _VISION, _IGNORE = 0, 1, 2


class InputNorm:
    """Subtract a frozen per-modality mean from every activation before the SAE."""

    def __init__(self, mu=None):
        self.mu = mu  # (2, d_model), rows indexed by modality code

    @torch.no_grad()
    def fit(self, dataset, shard_indices, device, exclusions=None):
        """Estimate the vision and text means over the given shards."""
        count = torch.zeros(2, dtype=torch.float64, device=device)
        h_sum = None
        for shard_idx in shard_indices:
            hidden, modality, boundaries, sample_meta = dataset.load_shard(
                dataset.shard_files[shard_idx])
            if exclusions is not None:
                exclusions(modality, boundaries, sample_meta)
            h = hidden.to(device=device, dtype=torch.float64)
            mod = modality.to(device)
            if h_sum is None:
                h_sum = torch.zeros(2, h.shape[1], dtype=torch.float64,
                                    device=device)
            for m in (_TEXT, _VISION):
                sel = mod == m
                count[m] += int(sel.sum().item())
                h_sum[m] += h[sel].sum(dim=0)
        if h_sum is None or bool((count == 0).any()):
            raise RuntimeError("input centering saw no tokens for a modality")
        self.mu = (h_sum / count[:, None]).to(torch.float32)
        return self

    def _rows(self, modality):
        idx = modality.clone().long()
        idx[idx == _IGNORE] = _TEXT
        return idx

    def apply(self, h, modality):
        if self.mu is None:
            return h
        return h - self.mu.to(h.device)[self._rows(modality)]

    def invert(self, h, modality):
        if self.mu is None:
            return h
        return h + self.mu.to(h.device)[self._rows(modality)]

    def state_dict(self):
        return {"mode": "per_modality", "scale": "none",
                "mu": None if self.mu is None else self.mu.cpu()}

    @classmethod
    def from_state_dict(cls, sd):
        return cls(mu=(sd or {}).get("mu"))

    def describe(self):
        if self.mu is None:
            return "input centering: none"
        return (f"input centering: |mu_text|={self.mu[_TEXT].norm():.2f} "
                f"|mu_vision|={self.mu[_VISION].norm():.2f}")
