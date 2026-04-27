from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml
from datasets import Audio, load_dataset
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from model.main_model import AccentIBModel
from utils.loss import build_total_loss
from utils.looger import TrainingLogger, build_run_name, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_speaker_id(filename: str) -> int:
    """Extract speaker id from CREMA-D filename.

    Example filename:
        1001_DFA_ANG_XX.wav
    """
    match = re.match(r"^(\d+)_", filename)
    if match is None:
        return 0
    return int(match.group(1))


def _accent_to_id(value: Any, num_accents: int) -> int:
    try:
        return int(value) % num_accents
    except Exception:  # noqa: BLE001
        pass

    value_str = str(value).strip().lower()
    lexical_map = {
        "caucasian": 0,
        "white": 0,
        "african american": 1,
        "black": 1,
        "asian": 2,
        "hispanic": 2,
        "latino": 2,
    }
    return lexical_map.get(value_str, 0) % num_accents


def load_accent_mapping(mapping_path: str | None, num_accents: int) -> dict[int, int]:
    """Load speaker->accent mapping from json/yaml/csv.

    Supported formats:
        json/yaml: {"1001": 0, "1002": 1}
        csv: columns include speaker_id(or actor_id) + accent_id(or accent/race/ethnicity)
    """
    if not mapping_path:
        return {}

    path = Path(mapping_path)
    if not path.exists():
        return {}

    suffix = path.suffix.lower()
    mapping: dict[int, int] = {}

    if suffix in {".yaml", ".yml", ".json"}:
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) if suffix in {".yaml", ".yml"} else json.load(f)

        if isinstance(raw, dict):
            for key, value in raw.items():
                try:
                    speaker_id = int(key)
                except Exception:  # noqa: BLE001
                    continue
                mapping[speaker_id] = _accent_to_id(value, num_accents)
        return mapping

    if suffix == ".csv":
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                speaker_raw = row.get("speaker_id") or row.get("actor_id") or row.get("SpeakerID") or row.get("ActorID")
                if not speaker_raw:
                    continue
                try:
                    speaker_id = int(speaker_raw)
                except Exception:  # noqa: BLE001
                    continue

                accent_raw = (
                    row.get("accent_id")
                    or row.get("accent")
                    or row.get("race")
                    or row.get("ethnicity")
                    or row.get("AccentID")
                    or row.get("Race")
                )
                if accent_raw is None:
                    continue

                mapping[speaker_id] = _accent_to_id(accent_raw, num_accents)
        return mapping

    return {}


def load_manifest_annotations(manifest_path: str | None) -> tuple[set[str], dict[str, int]]:
    """Load source_file constraints and per-file accent labels from jsonl manifest."""
    if not manifest_path:
        return set(), {}

    path = Path(manifest_path)
    if not path.exists():
        return set(), {}

    allowed_files: set[str] = set()
    file_to_accent: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:  # noqa: BLE001
                continue

            source_file = str(row.get("source_file", "")).strip()
            if not source_file:
                continue
            allowed_files.add(source_file)

            accent_id = row.get("accent_id")
            if accent_id is not None:
                try:
                    file_to_accent[source_file] = int(accent_id)
                except Exception:  # noqa: BLE001
                    pass

    return allowed_files, file_to_accent


class CremaDAccentDataset(Dataset[dict[str, Any]]):
    """CREMA-D dataset for accent encoder training.

    Each sample returns:
        waveform: torch.Tensor, shape: (num_samples,)
        emotion_label: int
        accent_label: int
        speaker_id: int
        speaker_label: int
        sample_rate: int
    """

    def __init__(
        self,
        cache_dir: str,
        split: str,
        sample_rate: int,
        max_audio_seconds: float,
        num_accents: int,
        accent_mapping_path: str | None = None,
        manifest_path: str | None = None,
        limit_samples: int | None = None,
        offline_mode: bool = True,
    ) -> None:
        super().__init__()

        if offline_mode:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"

        self.sample_rate = sample_rate
        self.max_audio_samples = int(max_audio_seconds * sample_rate)
        self.num_accents = num_accents
        self.accent_mapping = load_accent_mapping(accent_mapping_path, num_accents=num_accents)
        self.allowed_files, self.file_to_accent = load_manifest_annotations(manifest_path)

        ds = load_dataset("mteb/crema-d", cache_dir=cache_dir)
        self.dataset = ds[split].cast_column("audio", Audio(decode=False))
        self.indices = []
        if self.allowed_files:
            for i in range(len(self.dataset)):
                item = self.dataset[i]
                audio_blob = dict(item["audio"])
                filename = str(audio_blob.get("path", ""))
                if filename in self.allowed_files:
                    self.indices.append(i)
        else:
            self.indices = list(range(len(self.dataset)))

        if limit_samples is not None and limit_samples > 0:
            self.indices = self.indices[:limit_samples]

        speaker_ids: set[int] = set()
        emotion_ids: set[int] = set()
        for real_idx in self.indices:
            item = self.dataset[real_idx]
            audio_blob = dict(item["audio"])
            filename = str(audio_blob.get("path", ""))
            speaker_ids.add(parse_speaker_id(filename))
            emotion_ids.add(int(item["label"]))

        self.speaker_id_to_label = {speaker_id: idx for idx, speaker_id in enumerate(sorted(speaker_ids))}
        self.emotion_id_to_label = {emotion_id: idx for idx, emotion_id in enumerate(sorted(emotion_ids))}
        self.num_speakers = len(self.speaker_id_to_label)
        self.num_emotions = len(self.emotion_id_to_label)

    def __len__(self) -> int:
        return len(self.indices)

    def _decode_audio(self, audio_blob: dict[str, Any]) -> torch.Tensor:
        audio_bytes = audio_blob.get("bytes")
        if not audio_bytes:
            return torch.zeros(1, dtype=torch.float32)

        np_audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(np_audio.T)  # (channels, num_samples)

        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        waveform = waveform.squeeze(0)  # (num_samples,)
        if waveform.numel() > self.max_audio_samples:
            waveform = waveform[: self.max_audio_samples]

        if waveform.numel() == 0:
            return torch.zeros(1, dtype=torch.float32)

        return waveform.contiguous()

    def __getitem__(self, idx: int) -> dict[str, Any]:
        real_idx = self.indices[idx]
        item = self.dataset[real_idx]

        audio_blob = dict(item["audio"])
        filename = str(audio_blob.get("path", ""))
        waveform = self._decode_audio(audio_blob)

        emotion_label = self.emotion_id_to_label[int(item["label"])]
        speaker_id = parse_speaker_id(filename)
        speaker_label = self.speaker_id_to_label[speaker_id]

        if filename in self.file_to_accent:
            accent_label = int(self.file_to_accent[filename]) % self.num_accents
        elif speaker_id in self.accent_mapping:
            accent_label = self.accent_mapping[speaker_id]
        else:
            # Fallback pseudo-accent assignment (replace with demographics mapping for real training).
            accent_label = speaker_id % self.num_accents

        return {
            "waveform": waveform,
            "emotion_label": emotion_label,
            "accent_label": int(accent_label),
            "speaker_id": speaker_id,
            "speaker_label": speaker_label,
            "filename": filename,
        }


class CremaDCollator:
    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        waveforms = [s["waveform"] for s in samples]
        lengths = torch.tensor([w.size(0) for w in waveforms], dtype=torch.long)

        batch_size = len(samples)
        max_len = int(lengths.max().item())

        padded = torch.zeros((batch_size, max_len), dtype=torch.float32)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for i, wav in enumerate(waveforms):
            cur_len = wav.size(0)
            padded[i, :cur_len] = wav
            attention_mask[i, :cur_len] = 1

        accent_labels = torch.tensor([s["accent_label"] for s in samples], dtype=torch.long)
        emotion_labels = torch.tensor([s["emotion_label"] for s in samples], dtype=torch.long)
        speaker_ids = torch.tensor([s["speaker_id"] for s in samples], dtype=torch.long)
        speaker_labels = torch.tensor([s["speaker_label"] for s in samples], dtype=torch.long)

        return {
            "waveforms": padded,
            "attention_mask": attention_mask,
            "lengths": lengths,
            "accent_labels": accent_labels,
            "emotion_labels": emotion_labels,
            "speaker_ids": speaker_ids,
            "speaker_labels": speaker_labels,
            "sample_rate": self.sample_rate,
            "filenames": [s["filename"] for s in samples],
        }


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def build_dataloader(cfg: dict[str, Any], split: str) -> DataLoader[dict[str, Any]]:
    dataset_cfg = cfg["dataset"]
    train_cfg = cfg["train"]
    accent_cfg = cfg["accent_encoder"]

    dataset = CremaDAccentDataset(
        cache_dir=str(dataset_cfg.get("cache_dir", "./data")),
        split=split,
        sample_rate=int(dataset_cfg.get("sample_rate", 16000)),
        max_audio_seconds=float(dataset_cfg.get("max_audio_seconds", 8.0)),
        num_accents=int(accent_cfg.get("num_accents", 3)),
        accent_mapping_path=dataset_cfg.get("accent_mapping_path"),
        manifest_path=dataset_cfg.get("manifest_path"),
        limit_samples=dataset_cfg.get("limit_samples"),
        offline_mode=bool(dataset_cfg.get("offline_mode", True)),
    )

    return DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 4)),
        shuffle=bool(train_cfg.get("shuffle", True) if split == "train" else False),
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=bool(train_cfg.get("pin_memory", False)),
        collate_fn=CremaDCollator(sample_rate=int(dataset_cfg.get("sample_rate", 16000))),
        drop_last=bool(train_cfg.get("drop_last", False)),
    )


def format_loss_log(losses: dict[str, torch.Tensor]) -> str:
    return " ".join(
        [
            f"spk_task={losses['speaker_task'].item():.4f}",
            f"emo_task={losses['emotion_task'].item():.4f}",
            f"emo_fusion={losses['emotion_fusion'].item():.4f}",
            f"accent_ce={losses['accent_ce'].item():.4f}",
            f"vib={losses['vib'].item():.4f}",
            f"kl={losses['kl'].item():.4f}",
            f"recon={losses['recon'].item():.4f}",
            f"indep={losses['independence'].item():.4f}",
            f"adv_spk={losses['adv_spk'].item():.4f}",
            f"adv_emo={losses['adv_emo'].item():.4f}",
            f"adv={losses['adversarial'].item():.4f}",
            f"accent_total={losses['accent_total'].item():.4f}",
            f"total={losses['total'].item():.4f}",
        ]
    )


def build_run_metadata(
    cfg: dict[str, Any],
    device: torch.device,
    train_loader: DataLoader[dict[str, Any]],
    model: nn.Module,
    max_steps: int | None,
    run_name: str,
) -> dict[str, Any]:
    param_stats = count_parameters(model)
    train_cfg = cfg.get("train", {})
    dataset_cfg = cfg.get("dataset", {})
    loss_cfg = cfg.get("loss_weights", {})

    return {
        "run_name": run_name,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "command": " ".join(sys.argv),
        "device": str(device),
        "batches_per_epoch": len(train_loader),
        "max_steps": max_steps,
        "parameter_count": param_stats,
        "train_hparams": {
            "epochs": int(train_cfg.get("epochs", 10)),
            "batch_size": int(train_cfg.get("batch_size", 4)),
            "learning_rate": float(train_cfg.get("learning_rate", 1e-4)),
            "weight_decay": float(train_cfg.get("weight_decay", 1e-4)),
            "grad_clip_norm": float(train_cfg.get("grad_clip_norm", 5.0)),
            "seed": int(train_cfg.get("seed", 42)),
        },
        "dataset": {
            "cache_dir": str(dataset_cfg.get("cache_dir", "")),
            "sample_rate": int(dataset_cfg.get("sample_rate", 16000)),
            "max_audio_seconds": float(dataset_cfg.get("max_audio_seconds", 8.0)),
            "accent_mapping_path": dataset_cfg.get("accent_mapping_path"),
            "manifest_path": dataset_cfg.get("manifest_path"),
            "num_speakers": int(getattr(train_loader.dataset, "num_speakers", 0)),
            "num_emotions": int(getattr(train_loader.dataset, "num_emotions", 0)),
        },
        "loss_weights": loss_cfg,
    }


def configure_trainable_modules(model: nn.Module, cfg: dict[str, Any]) -> list[str]:
    """Optionally freeze parameters outside configured module prefixes."""
    train_cfg = cfg.get("train", {})
    raw_prefixes = train_cfg.get("trainable_modules")
    if not raw_prefixes:
        return []

    prefixes = [str(prefix).strip() for prefix in raw_prefixes if str(prefix).strip()]
    if not prefixes:
        return []

    for _, param in model.named_parameters():
        param.requires_grad = False

    matched_prefixes: set[str] = set()
    for name, param in model.named_parameters():
        for prefix in prefixes:
            if name == prefix or name.startswith(prefix + "."):
                param.requires_grad = True
                matched_prefixes.add(prefix)
                break

    if not matched_prefixes:
        raise ValueError(f"No parameters matched trainable_modules={prefixes}")

    return sorted(matched_prefixes)


def train(
    cfg: dict[str, Any],
    device: torch.device,
    max_steps_override: int | None = None,
    run_name: str | None = None,
) -> None:
    train_cfg = cfg["train"]
    loss_weights = cfg["loss_weights"]

    set_seed(int(train_cfg.get("seed", 42)))

    train_loader = build_dataloader(cfg, split=str(train_cfg.get("train_split", "train")))
    classifier_cfg = cfg.setdefault("classifier", {})
    classifier_cfg["num_speakers"] = int(getattr(train_loader.dataset, "num_speakers", classifier_cfg.get("num_speakers", 1)))
    classifier_cfg["num_emotions"] = int(getattr(train_loader.dataset, "num_emotions", classifier_cfg.get("num_emotions", 6)))

    model = AccentIBModel(cfg).to(device)
    matched_trainable_modules = configure_trainable_modules(model=model, cfg=cfg)
    optimizer = AdamW(
        params=[p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 5.0))
    epochs = int(train_cfg.get("epochs", 10))
    log_interval = int(train_cfg.get("log_interval", 10))

    output_dir = Path(str(train_cfg.get("output_dir", "./outputs")))
    resolved_run_name = run_name or build_run_name(prefix="accent_ib")
    logger = TrainingLogger(output_dir=output_dir, run_name=resolved_run_name)

    ckpt_dir = logger.run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_full_model = bool(train_cfg.get("save_full_model", False))

    max_steps = max_steps_override if max_steps_override is not None else train_cfg.get("max_steps")
    max_steps = int(max_steps) if max_steps is not None else None

    config_path = logger.run_dir / "config_resolved.yaml"
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    run_metadata = build_run_metadata(
        cfg=cfg,
        device=device,
        train_loader=train_loader,
        model=model,
        max_steps=max_steps,
        run_name=resolved_run_name,
    )
    logger.save_json("run_info.json", run_metadata)

    print(f"[Train] device={device} epochs={epochs} max_steps={max_steps}")
    print(f"[Train] batches_per_epoch={len(train_loader)}")
    print(f"[Train] run_dir={logger.run_dir}")
    if matched_trainable_modules:
        print(f"[Train] trainable_modules={matched_trainable_modules}")

    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()

        for step, batch_cpu in enumerate(train_loader, start=1):
            batch = move_batch_to_device(batch_cpu, device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch)
            losses = build_total_loss(outputs=outputs, batch=batch, weights=loss_weights)

            losses["total"].backward()
            if grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            global_step += 1
            lr = float(optimizer.param_groups[0]["lr"])
            logger.log_step(
                epoch=epoch,
                step=step,
                global_step=global_step,
                lr=lr,
                losses=losses,
            )

            if step == 1:
                print(
                    "[Shape] waveforms={} wavlm_hidden={} wavlm_pooled={} z_spk={} z_emo={} z_acc={} fused_emo={}".format(
                        tuple(batch["waveforms"].shape),
                        tuple(outputs["wavlm_hidden_states"].shape),
                        tuple(outputs["wavlm_pooled"].shape),
                        tuple(outputs["z_spk"].shape),
                        tuple(outputs["z_emo"].shape),
                        tuple(outputs["z_acc"].shape),
                        tuple(outputs["fused_emo"].shape),
                    )
                )

            if step % log_interval == 0 or step == 1:
                print(
                    f"[Epoch {epoch:02d} | Step {step:04d} | Global {global_step:06d}] "
                    + format_loss_log(losses)
                )

            if max_steps is not None and global_step >= max_steps:
                break

        if save_full_model:
            model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            # By default only save trainable params to avoid storing frozen backbone weights.
            model_state = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}

        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
            "save_full_model": save_full_model,
        }
        ckpt_path = ckpt_dir / f"accent_ib_epoch_{epoch:02d}.pt"
        torch.save(ckpt, ckpt_path)

        epoch_time = time.time() - epoch_start
        print(f"[Epoch {epoch:02d}] saved={ckpt_path} elapsed={epoch_time:.2f}s")
        logger.log_epoch(epoch=epoch, global_step=global_step, epoch_time_sec=epoch_time)

        if max_steps is not None and global_step >= max_steps:
            print("[Train] Reached max_steps, stop training.")
            break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SER model with hierarchical disentanglement and uncertainty-guided fusion")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml", help="yaml config path")
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda")
    parser.add_argument("--max_steps", type=int, default=None, help="override max steps for quick debug")
    parser.add_argument("--run_name", type=str, default=None, help="optional run name for logging folder")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    device = resolve_device(args.device)
    train(cfg=cfg, device=device, max_steps_override=args.max_steps, run_name=args.run_name)


if __name__ == "__main__":
    main()
