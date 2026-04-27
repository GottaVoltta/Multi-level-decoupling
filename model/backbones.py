from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import WavLMModel


class WavLMBackbone(nn.Module):
    """WavLM wrapper.

    Input:
        waveforms: torch.Tensor, shape: (batch_size, num_samples)
        attention_mask: torch.Tensor, shape: (batch_size, num_samples)

    Output:
        hidden_states: torch.Tensor, shape: (batch_size, num_frames, hidden_dim)
        pooled: torch.Tensor, shape: (batch_size, hidden_dim)
        frame_mask: torch.Tensor, shape: (batch_size, num_frames)
    """

    def __init__(self, pretrained_dir: str, freeze_backbone: bool = True) -> None:
        super().__init__()
        self.model = WavLMModel.from_pretrained(pretrained_dir)
        self.hidden_size = int(self.model.config.hidden_size)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()

    @staticmethod
    def _downsample_mask(attention_mask: torch.Tensor, target_len: int) -> torch.Tensor:
        """Downsample sample-level mask to frame-level mask."""
        frame_mask = F.interpolate(
            attention_mask.unsqueeze(1).float(),
            size=target_len,
            mode="nearest",
        ).squeeze(1)
        return frame_mask

    @staticmethod
    def _masked_mean(hidden_states: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        """Masked temporal average."""
        denom = frame_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (hidden_states * frame_mask.unsqueeze(-1)).sum(dim=1) / denom
        return pooled

    def forward(
        self,
        waveforms: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        grad_ctx = torch.no_grad() if self.freeze_backbone else contextlib.nullcontext()
        with grad_ctx:
            outputs = self.model(input_values=waveforms, attention_mask=attention_mask)
            hidden_states = outputs.last_hidden_state
        frame_mask = self._downsample_mask(attention_mask, hidden_states.size(1))
        pooled = self._masked_mean(hidden_states, frame_mask)
        return hidden_states, pooled, frame_mask


class TDNNBlock(nn.Module):
    """A basic TDNN block operating on sequence features."""

    def __init__(self, input_dim: int, output_dim: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.block = nn.Sequential(
            nn.Conv1d(input_dim, output_dim, kernel_size=kernel_size, dilation=dilation, padding=padding),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch_size, channels, num_frames)."""
        return self.block(x)


class SqueezeExcitation(nn.Module):
    """Channel attention with optional masking."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden_dim = max(channels // reduction, 32)
        self.fc1 = nn.Linear(channels, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, channels)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None) -> torch.Tensor:
        """x: (batch_size, channels, num_frames)."""
        if frame_mask is None:
            pooled = x.mean(dim=2)
        else:
            denom = frame_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = (x * frame_mask.unsqueeze(1)).sum(dim=2) / denom

        gate = torch.sigmoid(self.fc2(F.relu(self.fc1(pooled), inplace=False))).unsqueeze(-1)
        return x * gate


class ECAPAResidualBlock(nn.Module):
    """A lightweight ECAPA-style residual TDNN block."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float = 0.1) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=padding)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv3 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(channels)
        self.se = SqueezeExcitation(channels=channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None) -> torch.Tensor:
        residual = x
        out = self.activation(self.bn1(self.conv1(x)))
        out = self.activation(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.se(out, frame_mask)
        out = self.dropout(out)
        return self.activation(out + residual)


class AttentiveStatisticsPooling(nn.Module):
    """Attentive statistics pooling with mask support."""

    def __init__(self, channels: int, attention_channels: int = 128) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels, attention_channels, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(attention_channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None) -> torch.Tensor:
        """x: (batch_size, channels, num_frames)."""
        attn_logits = self.attention(x)
        if frame_mask is not None:
            invalid = frame_mask.unsqueeze(1) <= 0
            attn_logits = attn_logits.masked_fill(invalid, torch.finfo(attn_logits.dtype).min)

        attn = torch.softmax(attn_logits, dim=2)
        if frame_mask is not None:
            attn = attn * frame_mask.unsqueeze(1)
            attn = attn / attn.sum(dim=2, keepdim=True).clamp(min=1e-6)

        mean = (attn * x).sum(dim=2)
        second_moment = (attn * x.pow(2)).sum(dim=2)
        std = (second_moment - mean.pow(2)).clamp(min=1e-6).sqrt()
        return torch.cat([mean, std], dim=1)


class ECAPATDNNBackbone(nn.Module):
    """ECAPA-TDNN style speaker encoder over WavLM frame representations.

    Input:
        features: torch.Tensor, shape: (batch_size, num_frames, input_dim)
        frame_mask: torch.Tensor, shape: (batch_size, num_frames)

    Output:
        speaker_emb: torch.Tensor, shape: (batch_size, embedding_dim)
    """

    def __init__(
        self,
        input_dim: int,
        channels: int = 512,
        embedding_dim: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.channels = channels
        self.embedding_dim = embedding_dim

        self.layer1 = TDNNBlock(input_dim=input_dim, output_dim=channels, kernel_size=5, dilation=1)
        self.layer2 = ECAPAResidualBlock(channels=channels, kernel_size=3, dilation=2, dropout=dropout)
        self.layer3 = ECAPAResidualBlock(channels=channels, kernel_size=3, dilation=3, dropout=dropout)
        self.layer4 = ECAPAResidualBlock(channels=channels, kernel_size=3, dilation=4, dropout=dropout)
        self.mfa = nn.Sequential(
            nn.Conv1d(channels * 3, channels * 3, kernel_size=1),
            nn.BatchNorm1d(channels * 3),
            nn.ReLU(),
        )
        self.pool = AttentiveStatisticsPooling(channels=channels * 3)
        self.embedding_proj = nn.Linear(channels * 6, embedding_dim)
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, features: torch.Tensor, frame_mask: torch.Tensor | None) -> torch.Tensor:
        x = features.transpose(1, 2)  # (batch_size, input_dim, num_frames)
        x = self.layer1(x)
        x1 = self.layer2(x, frame_mask)
        x2 = self.layer3(x1, frame_mask)
        x3 = self.layer4(x2, frame_mask)
        aggregated = self.mfa(torch.cat([x1, x2, x3], dim=1))
        pooled = self.pool(aggregated, frame_mask)
        emb = self.embedding_proj(pooled)
        return self.output_norm(emb)


class Emotion2VecBackbone(nn.Module):
    """Emotion2Vec wrapper (FunASR).

    Input:
        waveforms: torch.Tensor, shape: (batch_size, num_samples)
        lengths: torch.Tensor, shape: (batch_size,)

    Output:
        emotion_emb: torch.Tensor, shape: (batch_size, embedding_dim)
    """

    def __init__(
        self,
        model_ref: str,
        embedding_dim: int = 768,
        run_device: str = "cpu",
    ) -> None:
        super().__init__()
        from funasr import AutoModel

        self.model = AutoModel(model=model_ref, device=run_device, disable_update=True)
        self.embedding_dim = embedding_dim
        self.run_device = run_device

    @staticmethod
    def _to_numpy_1d(value: Any) -> np.ndarray | None:
        if value is None:
            return None

        if isinstance(value, torch.Tensor):
            arr = value.detach().cpu().float().numpy()
        elif isinstance(value, np.ndarray):
            arr = value.astype(np.float32)
        elif isinstance(value, (list, tuple)):
            try:
                arr = np.asarray(value, dtype=np.float32)
            except Exception:  # noqa: BLE001
                return None
        else:
            return None

        if arr.ndim == 0:
            return None
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        return arr.reshape(-1).astype(np.float32)

    def _extract_embedding_from_payload(self, payload: Any) -> np.ndarray | None:
        if isinstance(payload, dict):
            for key in ("feats", "embedding", "embeddings", "xvector", "feature"):
                if key in payload:
                    arr = self._to_numpy_1d(payload[key])
                    if arr is not None and arr.size > 0:
                        return arr
            for value in payload.values():
                arr = self._extract_embedding_from_payload(value)
                if arr is not None:
                    return arr
            return None

        if isinstance(payload, (list, tuple)):
            for item in payload:
                arr = self._extract_embedding_from_payload(item)
                if arr is not None:
                    return arr
            return None

        return self._to_numpy_1d(payload)

    def _fit_dim(self, emb: np.ndarray | None) -> torch.Tensor:
        if emb is None:
            return torch.zeros(self.embedding_dim, dtype=torch.float32)

        if emb.size >= self.embedding_dim:
            return torch.from_numpy(emb[: self.embedding_dim]).float()

        out = np.zeros((self.embedding_dim,), dtype=np.float32)
        out[: emb.size] = emb
        return torch.from_numpy(out).float()

    def _infer_single(self, waveform_1d: np.ndarray, sample_rate: int) -> np.ndarray | None:
        try:
            result = self.model.generate(
                input=waveform_1d,
                fs=sample_rate,
                granularity="utterance",
                extract_embedding=True,
            )
            return self._extract_embedding_from_payload(result)
        except Exception:  # noqa: BLE001
            return None

    def forward(self, waveforms: torch.Tensor, lengths: torch.Tensor, sample_rate: int) -> torch.Tensor:
        device = waveforms.device
        waveforms_cpu = waveforms.detach().cpu()
        lengths_cpu = lengths.detach().cpu().long().tolist()

        embeddings: list[torch.Tensor] = []
        for index, length in enumerate(lengths_cpu):
            wav = waveforms_cpu[index, :length].numpy().astype(np.float32)
            emb_np = self._infer_single(wav, sample_rate=sample_rate)
            embeddings.append(self._fit_dim(emb_np))

        emb = torch.stack(embeddings, dim=0)
        return emb.to(device)
