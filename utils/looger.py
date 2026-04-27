from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn


def build_run_name(prefix: str = "accent_ib") -> str:
    """Build timestamp-based run name."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}"


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total/trainable/frozen parameters."""
    total = 0
    trainable = 0
    for p in model.parameters():
        num = int(p.numel())
        total += num
        if p.requires_grad:
            trainable += num
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
    }


class TrainingLogger:
    """Simple file logger for training steps and metadata."""

    def __init__(self, output_dir: str | Path, run_name: str) -> None:
        self.run_dir = Path(output_dir).resolve() / "runs" / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.run_dir / "train_steps.csv"
        self.jsonl_path = self.run_dir / "train_steps.jsonl"

        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "step",
                    "global_step",
                    "lr",
                    "speaker_task",
                    "emotion_task",
                    "emotion_fusion",
                    "accent_ce",
                    "vib",
                    "kl",
                    "recon",
                    "independence",
                    "adv_spk",
                    "adv_emo",
                    "adversarial",
                    "accent_total",
                    "total",
                ]
            )

    def save_json(self, filename: str, payload: dict[str, Any]) -> Path:
        path = self.run_dir / filename
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_text(self, filename: str, text: str) -> Path:
        path = self.run_dir / filename
        path.write_text(text, encoding="utf-8")
        return path

    def log_step(
        self,
        epoch: int,
        step: int,
        global_step: int,
        lr: float,
        losses: dict[str, torch.Tensor],
    ) -> None:
        row = {
            "epoch": int(epoch),
            "step": int(step),
            "global_step": int(global_step),
            "lr": float(lr),
            "speaker_task": float(losses["speaker_task"].item()),
            "emotion_task": float(losses["emotion_task"].item()),
            "emotion_fusion": float(losses["emotion_fusion"].item()),
            "accent_ce": float(losses["accent_ce"].item()),
            "vib": float(losses["vib"].item()),
            "kl": float(losses["kl"].item()),
            "recon": float(losses["recon"].item()),
            "independence": float(losses["independence"].item()),
            "adv_spk": float(losses["adv_spk"].item()),
            "adv_emo": float(losses["adv_emo"].item()),
            "adversarial": float(losses["adversarial"].item()),
            "accent_total": float(losses["accent_total"].item()),
            "total": float(losses["total"].item()),
        }

        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    row["epoch"],
                    row["step"],
                    row["global_step"],
                    row["lr"],
                    row["speaker_task"],
                    row["emotion_task"],
                    row["emotion_fusion"],
                    row["accent_ce"],
                    row["vib"],
                    row["kl"],
                    row["recon"],
                    row["independence"],
                    row["adv_spk"],
                    row["adv_emo"],
                    row["adversarial"],
                    row["accent_total"],
                    row["total"],
                ]
            )

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def log_epoch(self, epoch: int, global_step: int, epoch_time_sec: float) -> None:
        path = self.run_dir / "train_epochs.jsonl"
        payload = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "epoch_time_sec": float(epoch_time_sec),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
