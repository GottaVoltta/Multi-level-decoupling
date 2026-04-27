from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class UncertaintyOutput:
    """Container for uncertainty estimation outputs."""

    evidence: torch.Tensor
    uncertainty: torch.Tensor
    confidence: torch.Tensor
    purified: torch.Tensor


@dataclass
class FusionOutput:
    """Container for uncertainty-guided fusion outputs."""

    fused_emotion: torch.Tensor
    gamma: torch.Tensor
    beta: torch.Tensor
    spk_confidence: torch.Tensor
    acc_confidence: torch.Tensor
    spk_uncertainty: torch.Tensor
    acc_uncertainty: torch.Tensor
    z_spk_purified: torch.Tensor
    z_acc_purified: torch.Tensor


class UncertaintyEstimator(nn.Module):
    """Estimate feature reliability and produce a confidence gate."""

    def __init__(
        self,
        feature_dim: int,
        confidence_hidden_dim: int = 256,
        uncertainty_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.uncertainty_scale = float(uncertainty_scale or feature_dim)
        self.evidence_layer = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.Softplus(),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(1, confidence_hidden_dim),
            nn.GELU(),
            nn.Linear(confidence_hidden_dim, feature_dim),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> UncertaintyOutput:
        """z: (batch_size, feature_dim)."""
        evidence = self.evidence_layer(z)
        uncertainty = self.uncertainty_scale / (evidence.sum(dim=1, keepdim=True) + self.uncertainty_scale)
        confidence = self.confidence_head(uncertainty)
        purified = confidence * z
        return UncertaintyOutput(
            evidence=evidence,
            uncertainty=uncertainty,
            confidence=confidence,
            purified=purified,
        )


class UncertaintyGuidedFeatureFusion(nn.Module):
    """Uncertainty-guided FiLM-style feature fusion."""

    def __init__(
        self,
        feature_dim: int,
        confidence_hidden_dim: int = 256,
        modulation_hidden_dim: int = 768,
        uncertainty_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.spk_uncertainty = UncertaintyEstimator(
            feature_dim=feature_dim,
            confidence_hidden_dim=confidence_hidden_dim,
            uncertainty_scale=uncertainty_scale,
        )
        self.acc_uncertainty = UncertaintyEstimator(
            feature_dim=feature_dim,
            confidence_hidden_dim=confidence_hidden_dim,
            uncertainty_scale=uncertainty_scale,
        )
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, modulation_hidden_dim),
            nn.GELU(),
        )
        self.gamma_head = nn.Linear(modulation_hidden_dim, feature_dim)
        self.beta_head = nn.Linear(modulation_hidden_dim, feature_dim)
        self.output_norm = nn.LayerNorm(feature_dim)

    def forward(self, z_emo: torch.Tensor, z_spk: torch.Tensor, z_acc: torch.Tensor) -> FusionOutput:
        """All inputs are shaped as (batch_size, feature_dim)."""
        spk_out = self.spk_uncertainty(z_spk)
        acc_out = self.acc_uncertainty(z_acc)

        z_concat = torch.cat([spk_out.purified, acc_out.purified], dim=1)
        context = self.context_encoder(z_concat)
        gamma = self.gamma_head(context)
        beta = self.beta_head(context)
        fused_emotion = self.output_norm(gamma * z_emo + beta + z_emo)

        return FusionOutput(
            fused_emotion=fused_emotion,
            gamma=gamma,
            beta=beta,
            spk_confidence=spk_out.confidence,
            acc_confidence=acc_out.confidence,
            spk_uncertainty=spk_out.uncertainty,
            acc_uncertainty=acc_out.uncertainty,
            z_spk_purified=spk_out.purified,
            z_acc_purified=acc_out.purified,
        )
