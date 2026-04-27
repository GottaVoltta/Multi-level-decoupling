from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def classification_loss(logits: torch.Tensor | None, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy classification loss."""
    if logits is None:
        return torch.zeros((), device=labels.device, dtype=torch.float32)
    return F.cross_entropy(logits, labels)


def vib_kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || N(0, I)) for VIB."""
    kl_per_sample = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return kl_per_sample.mean()


def reconstruction_loss(recon_wavlm: torch.Tensor, wavlm_target: torch.Tensor) -> torch.Tensor:
    """Reconstruction MSE on pooled WavLM feature."""
    return F.mse_loss(recon_wavlm, wavlm_target)


def _cross_correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cross-correlation penalty."""
    if a.size(0) < 2:
        return torch.zeros((), device=a.device, dtype=a.dtype)

    a_center = a - a.mean(dim=0, keepdim=True)
    b_center = b - b.mean(dim=0, keepdim=True)
    a_norm = a_center / (a_center.std(dim=0, keepdim=True) + 1e-6)
    b_norm = b_center / (b_center.std(dim=0, keepdim=True) + 1e-6)
    corr = torch.matmul(a_norm.t(), b_norm) / (a.size(0) - 1)
    return corr.pow(2).mean()


def independence_loss(
    z_acc: torch.Tensor,
    z_spk: torch.Tensor,
    z_emo: torch.Tensor,
    weight_spk: float = 1.0,
    weight_emo: float = 1.0,
) -> torch.Tensor:
    """Encourage accent embedding to be independent from speaker/emotion factors."""
    return (
        weight_spk * _cross_correlation(z_acc, z_spk)
        + weight_emo * _cross_correlation(z_acc, z_emo)
    )


def build_total_loss(outputs: dict[str, Any], batch: dict[str, Any], weights: dict[str, float]) -> dict[str, torch.Tensor]:
    """Build method-aligned losses.

    Returns dict with keys:
        speaker_task, emotion_task, emotion_fusion, accent_ce, vib, kl,
        recon, independence, adv_spk, adv_emo, adversarial, accent_total, total
    """

    accent_ce = classification_loss(outputs["accent_logits"], batch["accent_labels"])
    l_kl = vib_kl_loss(outputs["mu"], outputs["logvar"])
    beta_kl = float(weights.get("vib_beta", weights.get("kl", 0.01)))
    l_vib = accent_ce + beta_kl * l_kl

    l_spk_task = classification_loss(outputs["speaker_logits"], batch["speaker_labels"])
    l_emo_task = classification_loss(outputs["emotion_aux_logits"], batch["emotion_labels"])
    l_emo_fusion = classification_loss(outputs["emotion_logits"], batch["emotion_labels"])

    l_recon = reconstruction_loss(outputs["recon_wavlm"], outputs["wavlm_pooled"].detach())
    l_indep = independence_loss(
        z_acc=outputs["z_acc"],
        z_spk=outputs["z_spk"],
        z_emo=outputs["z_emo"],
        weight_spk=float(weights.get("independence_spk", 1.0)),
        weight_emo=float(weights.get("independence_emo", 1.0)),
    )

    l_adv_spk = classification_loss(outputs["adv_spk_logits"], batch["speaker_labels"])
    l_adv_emo = classification_loss(outputs["adv_emo_logits"], batch["emotion_labels"])
    l_adv = (
        float(weights.get("adv_spk", 1.0)) * l_adv_spk
        + float(weights.get("adv_emo", 1.0)) * l_adv_emo
    )

    l_accent_total = (
        l_vib
        + float(weights.get("adversarial", 1.0)) * l_adv
        + float(weights.get("independence", 1.0)) * l_indep
        + float(weights.get("recon", 1.0)) * l_recon
    )

    total = (
        float(weights.get("accent_total", 1.0)) * l_accent_total
        + float(weights.get("speaker_task", weights.get("task", 1.0))) * l_spk_task
        + float(weights.get("emotion_task", weights.get("task", 1.0))) * l_emo_task
        + float(weights.get("emotion_fusion", 1.0)) * l_emo_fusion
    )

    return {
        "speaker_task": l_spk_task,
        "emotion_task": l_emo_task,
        "emotion_fusion": l_emo_fusion,
        "accent_ce": accent_ce,
        "vib": l_vib,
        "kl": l_kl,
        "recon": l_recon,
        "independence": l_indep,
        "adv_spk": l_adv_spk,
        "adv_emo": l_adv_emo,
        "adversarial": l_adv,
        "accent_total": l_accent_total,
        "total": total,
    }
