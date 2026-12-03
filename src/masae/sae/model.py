"""Modality-Aware Sparse Autoencoder (MA-SAE) and its training losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F

TEXT, VISION = 0, 1


def topk_activation(z_raw, k):
    """Keep the k largest activations per row and zero the rest."""
    if k <= 0:
        return torch.zeros_like(z_raw)
    if k >= z_raw.shape[-1]:
        return z_raw
    vals, idx = z_raw.topk(k, dim=-1)
    return torch.zeros_like(z_raw).scatter_(-1, idx, vals)


class ModalityAwareSAE(nn.Module):
    """Top-K SAE with code ``[vision | text | cross-modal]``.

    ``variant="topk"`` (default): each token spends ``k_mod`` in its own bank
    and ``k_bind`` in the cross-modal bank.
    ``variant="moe"``: a learned per-token router gates the token's own bank
    against the cross-modal bank, and the K winners are chosen jointly over
    the gated magnitudes.
    """

    VARIANTS = ("topk", "moe")

    def __init__(self, d_model=4096, k_visual=6144, k_text=6144,
                 k_binding=8192, topk_k=64, variant="topk", router_temp=1.0):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}, got {variant!r}")
        self.d_model = d_model
        self.k_visual = k_visual
        self.k_text = k_text
        self.k_binding = k_binding
        self.k_total = k_visual + k_text + k_binding
        self.topk_k = topk_k
        self.variant = variant
        self.router_temp = router_temp
        # Gate of the last encode() under "moe", read by router_balance_loss.
        self.last_router_gate = None

        self.W_enc = nn.Linear(d_model, self.k_total, bias=False)
        # W_dec.bias is the shared pre-encoder / reconstruction bias b.
        self.W_dec = nn.Linear(self.k_total, d_model, bias=True)

        nn.init.normal_(self.W_dec.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.W_dec.bias)
        with torch.no_grad():
            self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0)
            self.W_enc.weight.data = self.W_dec.weight.data.T.clone()

        # Built after the dictionary so both variants draw the same initial
        # weights at a given seed. Zero logits give a 0.5/0.5 gate, which the
        # 2x in _apply_topk turns into the identity.
        if variant == "moe":
            self.router = nn.Linear(d_model, 2)
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)

    @classmethod
    def from_config(cls, cfg, d_model=4096):
        """Rebuild the architecture recorded in a checkpoint's ``config``."""
        # Older checkpoints record topk_mode ("split" / "router") instead of variant.
        mode = cfg.get("topk_mode", "split")
        variant = cfg.get("variant", {"split": "topk", "router": "moe"}.get(mode))
        if variant is None:
            raise ValueError(f"Unsupported checkpoint topk_mode {mode!r}")
        return cls(d_model=cfg.get("d_model", d_model),
                   k_visual=cfg["k_visual"], k_text=cfg["k_text"],
                   k_binding=cfg["k_binding"], topk_k=cfg.get("topk_k", 64),
                   variant=variant, router_temp=cfg.get("router_temp", 1.0))

    @property
    def visual_slice(self):
        return slice(0, self.k_visual)

    @property
    def text_slice(self):
        return slice(self.k_visual, self.k_visual + self.k_text)

    @property
    def binding_slice(self):
        return slice(self.k_visual + self.k_text, self.k_total)

    def _split_budget(self, k_bank):
        k_mod = int(self.topk_k * k_bank / (k_bank + self.k_binding))
        return k_mod, self.topk_k - k_mod

    def _apply_topk(self, u, modality, gate=None):
        z = torch.zeros_like(u)
        for mod_val, mod_slice, k_bank in ((VISION, self.visual_slice, self.k_visual),
                                           (TEXT, self.text_slice, self.k_text)):
            mask = modality == mod_val
            if not mask.any():
                continue
            sub = u[mask]
            if self.variant == "moe":
                g = gate[mask]
                own = sub[:, mod_slice] * (2.0 * g[:, 0:1])
                cross = sub[:, self.binding_slice] * (2.0 * g[:, 1:2])
                kept = topk_activation(torch.cat([own, cross], dim=-1),
                                       self.topk_k)
                z[mask, mod_slice] = kept[:, :k_bank]
                z[mask, self.binding_slice] = kept[:, k_bank:]
                continue
            k_mod, k_bind = self._split_budget(k_bank)
            z[mask, mod_slice] = topk_activation(sub[:, mod_slice], k_mod)
            z[mask, self.binding_slice] = topk_activation(
                sub[:, self.binding_slice], k_bind)
        return z

    def encode(self, h, modality):
        """Return the sparse code and the pre-activations (for AuxK)."""
        h_c = h - self.W_dec.bias
        pre_act = self.W_enc(h_c)
        gate = None
        if self.variant == "moe":
            gate = F.softmax(self.router(h_c) / self.router_temp, dim=-1)
        self.last_router_gate = gate
        return self._apply_topk(F.relu(pre_act), modality, gate), pre_act

    def decode(self, z):
        return self.W_dec(z)

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0)

    def forward(self, h, modality):
        z, pre_act = self.encode(h, modality)
        return self.decode(z), z, pre_act


def reconstruction_loss(h, h_hat, modality):
    """Mean of the per-modality MSEs."""
    losses = [F.mse_loss(h_hat[modality == m], h[modality == m])
              for m in (VISION, TEXT) if (modality == m).any()]
    return sum(losses) / len(losses) if losses else F.mse_loss(h_hat, h)


def router_balance_loss(gate, modality, target=0.7):
    """Hold the batch-mean cross-modal gate near ``target``, separately per modality.

    Batch-level so single tokens may still route wholly to one bank; per
    modality so the more numerous vision tokens cannot satisfy it alone.
    """
    terms = [(gate[modality == m, 1].mean() - target) ** 2
             for m in (VISION, TEXT) if (modality == m).any()]
    return sum(terms) / len(terms) if terms else gate.sum() * 0.0


def gather_binding_means(z, modality, sample_ids, sae, min_samples=2):
    """Per-sample mean cross-modal activations over vision and text tokens."""
    z_bind = z[:, sae.binding_slice]
    b_v, b_t = [], []
    for sid in sample_ids.unique(sorted=True):
        smask = sample_ids == sid
        vis = smask & (modality == VISION)
        txt = smask & (modality == TEXT)
        if vis.any() and txt.any():
            b_v.append(z_bind[vis].mean(dim=0))
            b_t.append(z_bind[txt].mean(dim=0))
    if len(b_v) < min_samples:
        return None, None
    return torch.stack(b_v), torch.stack(b_t)


def barlow_twins_loss(z, modality, sample_ids, sae, lambda_off=0.005):
    """Barlow Twins alignment on the cross-modal bank."""
    b_v, b_t = gather_binding_means(z, modality, sample_ids, sae)
    if b_v is None:
        return torch.tensor(0.0, device=z.device)
    eps = 1e-5
    b_v = (b_v - b_v.mean(dim=0)) / (b_v.std(dim=0) + eps)
    b_t = (b_t - b_t.mean(dim=0)) / (b_t.std(dim=0) + eps)
    n, d = b_v.shape
    c = (b_v.T @ b_t) / n
    diag = c.diagonal()
    on_diag = (1 - diag).pow(2).mean()
    off_diag = (c.pow(2).sum() - diag.pow(2).sum()) / (d * d - d)
    return on_diag + lambda_off * off_diag


def auxk_loss(sae, h, h_hat, pre_act, dead_mask, k_aux=2048):
    """AuxK loss: dead features reconstruct the residual (Gao et al., 2025)."""
    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return torch.tensor(0.0, device=h.device)
    z_dead = topk_activation(pre_act[:, dead_mask], min(k_aux, n_dead))
    e_hat = z_dead @ sae.W_dec.weight[:, dead_mask].T
    return F.mse_loss(e_hat, h - h_hat)
