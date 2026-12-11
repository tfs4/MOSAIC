from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def squash(s: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    s2 = (s * s).sum(dim=dim, keepdim=True)
    scale = s2 / (1.0 + s2)
    return scale * s / (s.norm(dim=dim, keepdim=True) + eps)


class WeightedMarginLoss(nn.Module):
    def __init__(self, weights: torch.Tensor | None = None, m_plus: float = 0.9, m_minus: float = 0.1, lam: float = 0.5):
        super().__init__()
        self.m_plus = m_plus
        self.m_minus = m_minus
        self.lam = lam
        if weights is None:
            self.register_buffer("weights", torch.ones(9))
        else:
            self.register_buffer("weights", weights.float())

    def forward(self, v: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # v: [B, K, d], y: [B]
        B, K, _ = v.shape
        norms = v.norm(dim=-1)  # [B, K]
        t = F.one_hot(y.long(), num_classes=K).float()
        loss_pos = t * F.relu(self.m_plus - norms).pow(2)
        loss_neg = self.lam * (1.0 - t) * F.relu(norms - self.m_minus).pow(2)
        per = (loss_pos + loss_neg) * self.weights.view(1, -1)
        return per.sum(dim=1).mean()


class BaselineMLP(nn.Module):
    def __init__(self, n_genes: int, n_cls: int = 9, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_genes, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_cls),
        )

    def forward(self, mu: torch.Tensor, log_var: torch.Tensor | None = None):
        logits = self.net(mu)
        return {"logits": logits, "v": None, "coupling": None, "gates": None}


class PrimaryGeneCaps(nn.Module):
    def __init__(self, n_genes: int, n_primary: int = 24, d_p: int = 8, dropout: float = 0.2):
        super().__init__()
        self.n_primary = n_primary
        self.d_p = d_p
        self.proj = nn.Sequential(
            nn.Linear(n_genes, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_primary * d_p),
        )

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        h = self.proj(mu)
        u = h.view(mu.size(0), self.n_primary, self.d_p)
        return squash(u, dim=-1)


class LineageCaps(nn.Module):
    def __init__(self, n_primary: int = 24, d_p: int = 8, n_cls: int = 9, d_c: int = 16, n_iter: int = 3):
        super().__init__()
        self.n_primary = n_primary
        self.n_cls = n_cls
        self.d_c = d_c
        self.n_iter = n_iter
        self.W = nn.Parameter(0.01 * torch.randn(1, n_primary, n_cls, d_c, d_p))

    def forward(self, u: torch.Tensor, b0: torch.Tensor | None = None):
        # u: [B, M, d_p]
        B, M, d_p = u.shape
        W = self.W.expand(B, -1, -1, -1, -1)  # [B, M, K, d_c, d_p]
        u_hat = torch.einsum("bmp,bmjcp->bmjc", u, W)  # [B, M, K, d_c]
        b = torch.zeros(B, M, self.n_cls, device=u.device, dtype=u.dtype) if b0 is None else b0
        c = None
        v = None
        for _ in range(self.n_iter):
            c = torch.softmax(b, dim=2)  # [B, M, K]
            s = torch.einsum("bmj,bmjc->bjc", c, u_hat)
            v = squash(s, dim=-1)
            if self.n_iter > 1:
                agree = torch.einsum("bmjc,bjc->bmj", u_hat, v)
                b = b + agree
        return v, c


class GeneModuleCapsNet(nn.Module):
    def __init__(
        self,
        n_genes: int,
        n_cls: int = 9,
        n_primary: int = 24,
        d_p: int = 8,
        d_c: int = 16,
        n_iter: int = 3,
        use_unc_gate: bool = False,
        use_recon: bool = False,
    ):
        super().__init__()
        self.use_unc_gate = use_unc_gate
        self.use_recon = use_recon
        self.n_cls = n_cls
        self.d_c = d_c
        self.primary = PrimaryGeneCaps(n_genes, n_primary, d_p)
        self.lineage = LineageCaps(n_primary, d_p, n_cls, d_c, n_iter=n_iter)
        if use_unc_gate:
            self.gate = nn.Sequential(
                nn.Linear(n_genes, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, n_primary),
                nn.Sigmoid(),
            )
            self.b0_mod = nn.Linear(n_primary, n_cls)
        else:
            self.gate = None
            self.b0_mod = None
        if use_recon:
            self.decoder = nn.Sequential(
                nn.Linear(d_c, 128),
                nn.ReLU(),
                nn.Linear(128, n_genes),
            )
        else:
            self.decoder = None

    def forward(self, mu: torch.Tensor, log_var: torch.Tensor | None = None):
        u = self.primary(mu)
        gates = None
        b0 = None
        if self.use_unc_gate and log_var is not None:
            gates = self.gate(log_var)
            u = u * gates.unsqueeze(-1)
            b0 = self.b0_mod(gates).unsqueeze(1).expand(-1, u.size(1), -1)
        v, c = self.lineage(u, b0=b0)
        logits = v.norm(dim=-1)
        recon = None
        return {"logits": logits, "v": v, "coupling": c, "gates": gates, "recon": recon}

    def reconstruct(self, v: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        assert self.decoder is not None
        mask = F.one_hot(y.long(), num_classes=self.n_cls).float().unsqueeze(-1)
        v_masked = (v * mask).sum(dim=1)
        return self.decoder(v_masked)


def build_model(name: str, n_genes: int, n_cls: int = 9) -> nn.Module:
    if name == "Baseline_MLP_CE":
        return BaselineMLP(n_genes, n_cls)
    if name == "Control_MLP_Margin":
        return BaselineMLP(n_genes, n_cls)
    if name == "Control_Caps_R1":
        return GeneModuleCapsNet(n_genes, n_cls, n_iter=1)
    if name == "V1_CapsNet_Pure":
        return GeneModuleCapsNet(n_genes, n_cls, n_iter=3)
    if name == "V2_CapsNet_Recon":
        return GeneModuleCapsNet(n_genes, n_cls, n_iter=3, use_recon=True)
    if name == "V3_CapsNet_UncGated":
        return GeneModuleCapsNet(n_genes, n_cls, n_iter=3, use_unc_gate=True)
    raise ValueError(name)


MAIN_CONFIGS = [
    "Baseline_MLP_CE",
    "Control_MLP_Margin",
    "Control_Caps_R1",
    "V1_CapsNet_Pure",
    "V2_CapsNet_Recon",
    "V3_CapsNet_UncGated",
]
SNR_CONFIGS = ["Baseline_MLP_CE", "V1_CapsNet_Pure", "V3_CapsNet_UncGated"]
