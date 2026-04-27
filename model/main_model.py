from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.autograd import Function

from model.accent_encoder import AccentVIBEncoder
from model.backbones import ECAPATDNNBackbone, Emotion2VecBackbone, WavLMBackbone
from model.fusion import UncertaintyGuidedFeatureFusion


class _GradientReversalFn(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambda_adv: float) -> torch.Tensor:
        ctx.lambda_adv = lambda_adv
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambda_adv * grad_output, None


class GradientReversal(nn.Module):
    def __init__(self, lambda_adv: float = 1.0) -> None:
        super().__init__()
        self.lambda_adv = lambda_adv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFn.apply(x, self.lambda_adv)


class AccentIBModel(nn.Module):
    """Hierarchical disentanglement and uncertainty-guided fusion model.

    Batch Input:
        waveforms: torch.Tensor, shape: (batch_size, num_samples)
        attention_mask: torch.Tensor, shape: (batch_size, num_samples)
        lengths: torch.Tensor, shape: (batch_size,)
        sample_rate: int

    Output Dict (main tensors):
        wavlm_hidden_states: torch.Tensor, shape: (batch_size, num_frames, wavlm_hidden_dim)
        wavlm_pooled: torch.Tensor, shape: (batch_size, wavlm_hidden_dim)
        z_spk: torch.Tensor, shape: (batch_size, feature_dim)
        z_emo: torch.Tensor, shape: (batch_size, feature_dim)
        z_acc: torch.Tensor, shape: (batch_size, feature_dim)
        fused_emo: torch.Tensor, shape: (batch_size, feature_dim)
        mu: torch.Tensor, shape: (batch_size, latent_dim)
        logvar: torch.Tensor, shape: (batch_size, latent_dim)
        accent_logits: torch.Tensor, shape: (batch_size, num_accents)
        speaker_logits: torch.Tensor, shape: (batch_size, num_speakers)
        emotion_aux_logits: torch.Tensor, shape: (batch_size, num_emotions)
        emotion_logits: torch.Tensor, shape: (batch_size, num_emotions)
        recon_wavlm: torch.Tensor, shape: (batch_size, wavlm_hidden_dim)
        adv_spk_logits: torch.Tensor, shape: (batch_size, num_speakers)
        adv_emo_logits: torch.Tensor, shape: (batch_size, num_emotions)
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()

        models_cfg = cfg["models"]
        accent_cfg = cfg["accent_encoder"]
        adv_cfg = cfg.get("adversarial", {})
        fusion_cfg = cfg.get("fusion", {})
        classifier_cfg = cfg.get("classifier", {})

        wavlm_cfg = models_cfg["wavlm"]
        self.wavlm = WavLMBackbone(
            pretrained_dir=wavlm_cfg["local_dir"],
            freeze_backbone=bool(wavlm_cfg.get("freeze_backbone", True)),
        )
        self.feature_dim = int(fusion_cfg.get("feature_dim", self.wavlm.hidden_size))

        ecapa_cfg = models_cfg.get("ecapa_tdnn", {})
        self.ecapa_dim = int(ecapa_cfg.get("embedding_dim", self.feature_dim))
        self.ecapa = ECAPATDNNBackbone(
            input_dim=self.wavlm.hidden_size,
            channels=int(ecapa_cfg.get("channels", 512)),
            embedding_dim=self.ecapa_dim,
            dropout=float(ecapa_cfg.get("dropout", 0.1)),
        )
        self.spk_projector = self._build_projector(self.ecapa_dim, self.feature_dim)

        emo_cfg = models_cfg.get("emotion2vec", {})
        self.emo_dim = int(emo_cfg.get("embedding_dim", self.feature_dim))
        emo_model_ref = str(emo_cfg.get("local_dir", emo_cfg.get("pretrained_id", "")))
        self.emotion2vec = Emotion2VecBackbone(
            model_ref=emo_model_ref,
            embedding_dim=self.emo_dim,
            run_device=str(emo_cfg.get("run_device", "cpu")),
        )
        self.emo_projector = self._build_projector(self.emo_dim, self.feature_dim)

        self.latent_dim = int(accent_cfg.get("latent_dim", self.feature_dim))
        self.accent_encoder = AccentVIBEncoder(
            input_dim=self.wavlm.hidden_size,
            hidden_dim=int(accent_cfg.get("hidden_dim", self.feature_dim)),
            latent_dim=self.latent_dim,
            num_accents=int(accent_cfg.get("num_accents", 3)),
            dropout=float(accent_cfg.get("dropout", 0.1)),
        )
        self.acc_projector = self._build_projector(self.latent_dim, self.feature_dim)

        recon_hidden_dim = int(accent_cfg.get("recon_hidden_dim", self.feature_dim))
        self.reconstructor = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, recon_hidden_dim),
            nn.GELU(),
            nn.Linear(recon_hidden_dim, self.wavlm.hidden_size),
        )

        self.fusion = UncertaintyGuidedFeatureFusion(
            feature_dim=self.feature_dim,
            confidence_hidden_dim=int(fusion_cfg.get("confidence_hidden_dim", 256)),
            modulation_hidden_dim=int(fusion_cfg.get("modulation_hidden_dim", self.feature_dim)),
            uncertainty_scale=float(fusion_cfg.get("uncertainty_scale", self.feature_dim)),
        )

        self.num_speakers = int(classifier_cfg.get("num_speakers") or 1)
        self.num_emotions = int(classifier_cfg.get("num_emotions") or 6)
        classifier_hidden_dim = int(classifier_cfg.get("hidden_dim", self.feature_dim))
        classifier_dropout = float(classifier_cfg.get("dropout", 0.1))

        self.speaker_classifier = self._build_classifier(
            input_dim=self.feature_dim,
            hidden_dim=classifier_hidden_dim,
            output_dim=self.num_speakers,
            dropout=classifier_dropout,
        )
        self.emotion_aux_classifier = self._build_classifier(
            input_dim=self.feature_dim,
            hidden_dim=classifier_hidden_dim,
            output_dim=self.num_emotions,
            dropout=classifier_dropout,
        )
        self.emotion_classifier = self._build_classifier(
            input_dim=self.feature_dim,
            hidden_dim=classifier_hidden_dim,
            output_dim=self.num_emotions,
            dropout=classifier_dropout,
        )

        self.grl = GradientReversal(lambda_adv=float(adv_cfg.get("lambda", 1.0)))
        adv_hidden_dim = int(adv_cfg.get("hidden_dim", self.feature_dim))
        adv_dropout = float(adv_cfg.get("dropout", 0.1))
        self.adv_spk_head = self._build_classifier(
            input_dim=self.feature_dim,
            hidden_dim=adv_hidden_dim,
            output_dim=self.num_speakers,
            dropout=adv_dropout,
        )
        self.adv_emo_head = self._build_classifier(
            input_dim=self.feature_dim,
            hidden_dim=adv_hidden_dim,
            output_dim=self.num_emotions,
            dropout=adv_dropout,
        )

    @staticmethod
    def _build_projector(input_dim: int, output_dim: int) -> nn.Module:
        if input_dim == output_dim:
            return nn.Identity()
        return nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
        )

    @staticmethod
    def _build_classifier(input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> nn.Module:
        return nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor | None]:
        waveforms: torch.Tensor = batch["waveforms"]
        attention_mask: torch.Tensor = batch["attention_mask"]
        sample_rate = int(batch["sample_rate"])

        wavlm_hidden_states, wavlm_pooled, frame_mask = self.wavlm(waveforms=waveforms, attention_mask=attention_mask)

        vib_out = self.accent_encoder(wavlm_pooled)
        z_acc = self.acc_projector(vib_out.z)
        recon_wavlm = self.reconstructor(z_acc)

        z_spk_raw = self.ecapa(features=wavlm_hidden_states, frame_mask=frame_mask)
        z_spk = self.spk_projector(z_spk_raw)
        z_emo_raw = self.emotion2vec(
            waveforms=waveforms,
            lengths=batch["lengths"],
            sample_rate=sample_rate,
        )
        z_emo = self.emo_projector(z_emo_raw)

        speaker_logits = self.speaker_classifier(z_spk)
        emotion_aux_logits = self.emotion_aux_classifier(z_emo)
        fusion_out = self.fusion(z_emo=z_emo, z_spk=z_spk, z_acc=z_acc)
        emotion_logits = self.emotion_classifier(fusion_out.fused_emotion)

        z_adv = self.grl(z_acc)
        adv_spk_logits = self.adv_spk_head(z_adv)
        adv_emo_logits = self.adv_emo_head(z_adv)

        return {
            "wavlm_hidden_states": wavlm_hidden_states,
            "wavlm_pooled": wavlm_pooled,
            "frame_mask": frame_mask,
            "z_spk": z_spk,
            "z_emo": z_emo,
            "z_acc": z_acc,
            "mu": vib_out.mu,
            "logvar": vib_out.logvar,
            "accent_logits": vib_out.logits,
            "speaker_logits": speaker_logits,
            "emotion_aux_logits": emotion_aux_logits,
            "fused_emo": fusion_out.fused_emotion,
            "emotion_logits": emotion_logits,
            "recon_wavlm": recon_wavlm,
            "spk_confidence": fusion_out.spk_confidence,
            "acc_confidence": fusion_out.acc_confidence,
            "spk_uncertainty": fusion_out.spk_uncertainty,
            "acc_uncertainty": fusion_out.acc_uncertainty,
            "z_spk_purified": fusion_out.z_spk_purified,
            "z_acc_purified": fusion_out.z_acc_purified,
            "gamma": fusion_out.gamma,
            "beta": fusion_out.beta,
            "adv_spk_logits": adv_spk_logits,
            "adv_emo_logits": adv_emo_logits,
        }
