"""
# PyTorch PatchUQNet (MC-Dropout + GNLL), KS drift & Graph risk scorer
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import networkx as nx
import numpy as np
from scipy.stats import ks_2samp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sim import FEATURE_NAMES


@dataclass
class TelemetryInference:
    uav_id: int
    timestep: int
    nll_score: float
    threshold: float
    is_anomaly: bool
    epistemic_uncertainty: float
    aleatoric_uncertainty: float
    channel_z2: Dict[str, float]
    ks_pvalues: Dict[str, float]


class PatchUQNet(nn.Module):
    """Causal patch-based time-series Transformer predicting next-step mean & log-variance."""

    def __init__(
        self,
        hist_len: int = 12,
        patch_len: int = 4,
        num_features: int = 6,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if hist_len % patch_len != 0:
            raise ValueError("hist_len must be divisible by patch_len.")
        self.hist_len = hist_len
        self.patch_len = patch_len
        self.num_patches = hist_len // patch_len
        self.num_features = num_features

        self.patch_proj = nn.Linear(patch_len * num_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head_dropout = nn.Dropout(dropout)
        self.mu_head = nn.Linear(d_model, num_features)
        self.logvar_head = nn.Linear(d_model, num_features)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, hist_len, num_features)
        bsz, _, feat_dim = x.shape
        patches = x.reshape(bsz, self.num_patches, self.patch_len * feat_dim)
        h = self.patch_proj(patches) + self.pos_emb
        h = self.encoder(h)
        pooled = self.head_dropout(h[:, -1, :])
        mu = self.mu_head(pooled)
        logvar = torch.clamp(self.logvar_head(pooled), min=-5.0, max=3.0)
        return mu, logvar


class SwarmAnomalyDetector:
    """Self-supervised PatchUQNet with conformal thresholding and KS drift verification."""

    def __init__(self, hist_len: int = 12, patch_len: int = 4, seed: int = 42) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.hist_len = hist_len
        self.model = PatchUQNet(hist_len=hist_len, patch_len=patch_len, num_features=len(FEATURE_NAMES))
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.threshold_: float = 3.0
        self.epistemic_cal_p99_: float = 0.5
        self.baseline_ref_: np.ndarray | None = None

    def _make_windows(self, data_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        n_uavs, steps, _ = data_norm.shape
        for u in range(n_uavs):
            for t in range(self.hist_len, steps):
                xs.append(data_norm[u, t - self.hist_len : t])
                ys.append(data_norm[u, t])
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

    def fit(
        self,
        train_telemetry: np.ndarray,
        epochs: int = 25,
        batch_size: int = 64,
        lr: float = 2e-3,
        alpha: float = 0.01,
    ) -> None:
        # Strict temporal split: 80% self-supervised training, 20% held-out conformal calibration
        split_t = int(train_telemetry.shape[1] * 0.8)
        tr_raw = train_telemetry[:, :split_t, :]
        cal_raw = train_telemetry[:, split_t - self.hist_len :, :]

        self.mean_ = tr_raw.mean(axis=(0, 1), keepdims=True)
        self.std_ = np.maximum(tr_raw.std(axis=(0, 1), keepdims=True), 1e-6)
        self.baseline_ref_ = tr_raw.reshape(-1, len(FEATURE_NAMES))

        tr_norm = (tr_raw - self.mean_) / self.std_
        cal_norm = (cal_raw - self.mean_) / self.std_

        x_tr, y_tr = self._make_windows(tr_norm)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
            batch_size=batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                mu, logvar = self.model(xb)
                var = torch.exp(logvar)
                loss = 0.5 * ((yb - mu) ** 2 / var + logvar).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

        # Finite-sample conformal calibration on clean held-out telemetry
        x_cal, y_cal = self._make_windows(cal_norm)
        cal_scores, cal_epi = [], []
        for i in range(len(x_cal)):
            score, epi, _, _ = self._score_normalized(x_cal[i], y_cal[i], mc_samples=8)
            cal_scores.append(score)
            cal_epi.append(epi)

        n_cal = len(cal_scores)
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        self.threshold_ = float(np.quantile(cal_scores, q_level))
        self.epistemic_cal_p99_ = float(np.quantile(cal_epi, 0.99))

    @torch.no_grad()
    def _score_normalized(
        self,
        hist_norm: np.ndarray,
        target_norm: np.ndarray,
        mc_samples: int = 8,
    ) -> Tuple[float, float, float, np.ndarray]:
        # Enable MC Dropout only (no BatchNorm layers exist in PatchUQNet)
        self.model.train()
        x_batch = torch.from_numpy(hist_norm).unsqueeze(0).repeat(mc_samples, 1, 1)
        mu, logvar = self.model(x_batch)

        mu_mean = mu.mean(dim=0)
        epi_var = mu.var(dim=0, unbiased=False)
        alea_var = torch.exp(logvar).mean(dim=0)
        total_var = alea_var + epi_var + 1e-4

        y_t = torch.from_numpy(target_norm)
        z2 = ((y_t - mu_mean) ** 2) / total_var
        nll = float(0.5 * (z2 + torch.log(total_var)).mean().item())
        return (
            nll,
            float(epi_var.mean().item()),
            float(alea_var.mean().item()),
            z2.numpy(),
        )

    def predict_step(
        self,
        uav_id: int,
        timestep: int,
        raw_window: np.ndarray,
        raw_target: np.ndarray,
        mc_samples: int = 8,
    ) -> TelemetryInference:
        assert self.mean_ is not None and self.std_ is not None and self.baseline_ref_ is not None
        mean_1d = self.mean_.squeeze()
        std_1d = self.std_.squeeze()

        hist_norm = ((raw_window - mean_1d) / std_1d).astype(np.float32)
        target_norm = ((raw_target - mean_1d) / std_1d).astype(np.float32)

        nll, epi, alea, z2 = self._score_normalized(hist_norm, target_norm, mc_samples=mc_samples)

        # Two-sample KS statistical drift check over the rolling window (SR 11-7 style)
        ks_pvals: Dict[str, float] = {}
        recent_block = np.vstack([raw_window, raw_target[None, :]])
        for idx, name in enumerate(FEATURE_NAMES):
            _, pval = ks_2samp(self.baseline_ref_[::4, idx], recent_block[:, idx])
            ks_pvals[name] = float(pval)

        return TelemetryInference(
            uav_id=uav_id,
            timestep=timestep,
            nll_score=nll,
            threshold=self.threshold_,
            is_anomaly=nll > self.threshold_,
            epistemic_uncertainty=epi,
            aleatoric_uncertainty=alea,
            channel_z2={name: float(z2[i]) for i, name in enumerate(FEATURE_NAMES)},
            ks_pvalues=ks_pvals,
        )