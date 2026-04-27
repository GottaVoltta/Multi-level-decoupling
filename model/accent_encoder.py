from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class AccentVIBOutput:
    """Container for VIB accent encoder outputs."""

    z: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    logits: torch.Tensor


class AccentVIBEncoder(nn.Module):
    """Variational Information Bottleneck accent encoder.

    Input:
        x: torch.Tensor, shape: (batch_size, wavlm_hidden_dim)
    Output:
        AccentVIBOutput:
            z:      (batch_size, latent_dim)
            mu:     (batch_size, latent_dim)
            logvar: (batch_size, latent_dim)
            logits: (batch_size, num_accents)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_accents: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_accents = num_accents

        self.backbone = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_accents),
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + std * eps.

        Args:
            mu: torch.Tensor, shape: (batch_size, latent_dim)
            logvar: torch.Tensor, shape: (batch_size, latent_dim)

        Returns:
            z: torch.Tensor, shape: (batch_size, latent_dim)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> AccentVIBOutput:
        """Forward pass for accent VIB encoder.

        Args:
            x: torch.Tensor, shape: (batch_size, wavlm_hidden_dim)

        Returns:
            AccentVIBOutput
        """
        h = self.backbone(x)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        z = self.reparameterize(mu, logvar)
        logits = self.classifier(z)
        return AccentVIBOutput(z=z, mu=mu, logvar=logvar, logits=logits)
