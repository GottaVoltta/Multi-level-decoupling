from __future__ import annotations

import argparse
import io
import json
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from datasets import Audio, load_dataset
from transformers import WavLMModel


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def save_png_gray(path: Path, image: np.ndarray) -> None:
    """Save uint8 grayscale image as PNG without external image libs.

    Args:
        path: output png path
        image: np.ndarray, shape (H, W), dtype=uint8
    """
    if image.dtype != np.uint8:
        raise TypeError("image must be uint8")
    if image.ndim != 2:
        raise ValueError("image must be 2D grayscale")

    h, w = image.shape
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)  # gray, no interlace
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(h))
    idat = zlib.compress(raw, level=9)

    png_data = b"\x89PNG\r\n\x1a\n"
    png_data += _png_chunk(b"IHDR", ihdr)
    png_data += _png_chunk(b"IDAT", idat)
    png_data += _png_chunk(b"IEND", b"")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_data)


def save_png_rgb(path: Path, image: np.ndarray) -> None:
    """Save uint8 RGB image as PNG without external image libs.

    Args:
        path: output png path
        image: np.ndarray, shape (H, W, 3), dtype=uint8
    """
    if image.dtype != np.uint8:
        raise TypeError("image must be uint8")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be RGB (H, W, 3)")

    h, w, _ = image.shape
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # rgb, no interlace
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(h))
    idat = zlib.compress(raw, level=9)

    png_data = b"\x89PNG\r\n\x1a\n"
    png_data += _png_chunk(b"IHDR", ihdr)
    png_data += _png_chunk(b"IDAT", idat)
    png_data += _png_chunk(b"IEND", b"")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot WavLM feature spectrogram-like images from CREMA-D manifest")
    parser.add_argument(
        "--manifest",
        type=str,
        default="./data/accent_cremad/manifests/cremad_accent_balanced.jsonl",
        help="Path to balanced manifest jsonl",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="./data",
        help="Hugging Face datasets cache dir",
    )
    parser.add_argument(
        "--wavlm_dir",
        type=str,
        default="./pretrained/wavlm",
        help="Local WavLM pretrained dir",
    )
    parser.add_argument(
        "--representation",
        type=str,
        default="conv",
        choices=["conv", "last_hidden"],
        help="Which WavLM representation to visualize",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./outputs/wavlm_spectrograms",
        help="Output directory for images",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Target audio sample rate",
    )
    parser.add_argument(
        "--samples_per_pair",
        type=int,
        default=1,
        help="How many samples per (accent, emotion) pair",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional hard cap on total sample count",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for WavLM inference",
    )
    parser.add_argument(
        "--image_height",
        type=int,
        default=256,
        help="Output image height (feature bins)",
    )
    parser.add_argument(
        "--image_width",
        type=int,
        default=256,
        help="Output image width (time frames). Use <=0 to keep original frame count.",
    )
    parser.add_argument(
        "--colormap",
        type=str,
        default="magma_like",
        choices=["gray", "magma_like", "inferno_like"],
        help="Color map style",
    )
    parser.add_argument(
        "--render_mode",
        type=str,
        default="fft",
        choices=["raw", "fft"],
        help="Feature rendering mode: raw(hidden map) or fft(spectrogram-like)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.9,
        help="Gamma for contrast shaping (larger = darker background)",
    )
    return parser.parse_args()


def select_manifest_rows(
    manifest_path: Path,
    samples_per_pair: int,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["accent_label"]), str(row["emotion_name"]))
            groups[key].append(row)

    selected: list[dict[str, Any]] = []
    for key in sorted(groups.keys()):
        selected.extend(groups[key][:samples_per_pair])

    if max_samples is not None:
        selected = selected[:max_samples]

    return selected


def decode_audio(audio_blob: dict[str, Any], target_sr: int) -> np.ndarray:
    audio_bytes = audio_blob.get("bytes")
    if not audio_bytes:
        return np.zeros((1,), dtype=np.float32)

    np_audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    wav = np_audio.mean(axis=1).astype(np.float32)  # mono

    if sr != target_sr:
        wav_t = torch.from_numpy(wav).unsqueeze(0)
        wav_t = torchaudio.functional.resample(wav_t, sr, target_sr)
        wav = wav_t.squeeze(0).numpy().astype(np.float32)

    if wav.size == 0:
        wav = np.zeros((1,), dtype=np.float32)
    return wav


def build_file_to_audio_map(cache_dir: str) -> tuple[Any, dict[str, int]]:
    ds = load_dataset("mteb/crema-d", cache_dir=cache_dir)["train"].cast_column("audio", Audio(decode=False))
    mapping: dict[str, int] = {}
    for idx in range(len(ds)):
        audio_blob = dict(ds[idx]["audio"])
        file_name = str(audio_blob.get("path", ""))
        if file_name:
            mapping[file_name] = idx
    return ds, mapping


def _build_magma_like_lut() -> np.ndarray:
    """Build a magma-like color lookup table, shape (256, 3)."""
    anchors = np.array(
        [
            [0, 0, 4],
            [25, 9, 57],
            [59, 15, 112],
            [101, 21, 110],
            [146, 37, 103],
            [190, 57, 84],
            [225, 84, 60],
            [243, 128, 38],
            [251, 172, 67],
            [252, 218, 122],
            [252, 253, 191],
        ],
        dtype=np.float32,
    )
    x = np.linspace(0.0, 1.0, anchors.shape[0], dtype=np.float32)
    xi = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.stack([np.interp(xi, x, anchors[:, c]) for c in range(3)], axis=1)
    return np.clip(lut, 0, 255).astype(np.uint8)


def _build_inferno_like_lut() -> np.ndarray:
    """Build an inferno-like color lookup table, shape (256, 3)."""
    anchors = np.array(
        [
            [0, 0, 4],
            [20, 11, 52],
            [58, 15, 93],
            [95, 19, 110],
            [138, 33, 104],
            [178, 54, 84],
            [214, 82, 58],
            [239, 121, 35],
            [251, 168, 18],
            [253, 216, 77],
            [252, 255, 164],
        ],
        dtype=np.float32,
    )
    x = np.linspace(0.0, 1.0, anchors.shape[0], dtype=np.float32)
    xi = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.stack([np.interp(xi, x, anchors[:, c]) for c in range(3)], axis=1)
    return np.clip(lut, 0, 255).astype(np.uint8)


def _smooth_map(feat_map: np.ndarray) -> np.ndarray:
    """Light 2D smoothing to reduce blocky/noisy artifacts."""
    t = torch.from_numpy(feat_map).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    t = F.avg_pool2d(t, kernel_size=(3, 3), stride=1, padding=(1, 1))
    t = F.avg_pool2d(t, kernel_size=(1, 5), stride=1, padding=(0, 2))
    return t.squeeze(0).squeeze(0).numpy()


def feature_to_norm_map(
    feature_map: np.ndarray,
    image_height: int,
    image_width: int,
    gamma: float,
    render_mode: str,
) -> np.ndarray:
    """Convert WavLM feature map to normalized map in [0, 1].

    Input:
        feature_map: shape (hidden_dim, frames)
    Output:
        norm_map: shape (image_height, frames), float32 in [0, 1]
    """
    if feature_map.size == 0:
        return np.zeros((1, 1), dtype=np.float32)

    base = feature_map.astype(np.float32)
    if render_mode == "fft":
        # Transform hidden-axis variations into pseudo-frequency bins.
        # This yields a much more spectrogram-like visual structure.
        centered = base - base.mean(axis=0, keepdims=True)
        feat = np.abs(np.fft.rfft(centered, axis=0)).astype(np.float32)
        # Place lower pseudo-frequencies near bottom.
        feat = np.flipud(feat).copy()
    else:
        feat = np.abs(base).astype(np.float32)
        order = np.argsort(feat.mean(axis=1))
        feat = feat[order]

    # Resize vertical axis to fixed height for consistent visual style.
    feat_t = torch.from_numpy(feat).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    target_w = feat.shape[1] if image_width <= 0 else max(1, image_width)
    feat_rs = F.interpolate(
        feat_t,
        size=(max(1, image_height), target_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0).numpy()
    feat_rs = _smooth_map(feat_rs)

    # Log compression + robust normalization.
    feat_log = np.log1p(feat_rs)
    lo = float(np.percentile(feat_log, 5.0))
    hi = float(np.percentile(feat_log, 99.0))
    if hi <= lo:
        lo = float(feat_log.min())
        hi = float(feat_log.max())

    norm = (feat_log - lo) / (hi - lo + 1e-8)
    norm = np.clip(norm, 0.0, 1.0).astype(np.float32)
    norm = np.power(norm, gamma, dtype=np.float32)
    return norm


def to_gray_uint8(norm_map: np.ndarray) -> np.ndarray:
    return (np.clip(norm_map, 0.0, 1.0) * 255.0).astype(np.uint8)


def to_magma_like_uint8(norm_map: np.ndarray) -> np.ndarray:
    lut = _build_magma_like_lut()
    idx = (np.clip(norm_map, 0.0, 1.0) * 255.0).astype(np.uint8)
    return lut[idx]


def to_inferno_like_uint8(norm_map: np.ndarray) -> np.ndarray:
    lut = _build_inferno_like_lut()
    idx = (np.clip(norm_map, 0.0, 1.0) * 255.0).astype(np.uint8)
    return lut[idx]


def main() -> None:
    args = parse_args()

    manifest_path = Path(args.manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = select_manifest_rows(
        manifest_path=manifest_path,
        samples_per_pair=args.samples_per_pair,
        max_samples=args.max_samples,
    )
    if len(rows) == 0:
        raise RuntimeError("No rows selected from manifest.")

    print(f"[1/5] selected samples: {len(rows)}")

    print("[2/5] loading CREMA-D cached audio index ...")
    ds, file_to_idx = build_file_to_audio_map(cache_dir=args.cache_dir)

    prepared: list[dict[str, Any]] = []
    print("[3/5] decoding waveforms ...")
    for row in rows:
        src = str(row["source_file"])
        idx = file_to_idx.get(src)
        if idx is None:
            continue
        item = ds[idx]
        wav = decode_audio(dict(item["audio"]), target_sr=args.sample_rate)
        prepared.append(
            {
                "meta": row,
                "waveform": wav,
                "num_samples": int(wav.shape[0]),
            }
        )

    if len(prepared) == 0:
        raise RuntimeError("No audio decoded from selected rows.")

    print(f"decoded samples: {len(prepared)}")

    print("[4/5] loading WavLM and extracting feature maps ...")
    model = WavLMModel.from_pretrained(args.wavlm_dir)
    model.eval()

    exported: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(prepared), args.batch_size):
            batch = prepared[start : start + args.batch_size]
            max_len = max(x["num_samples"] for x in batch)

            wav_batch = torch.zeros((len(batch), max_len), dtype=torch.float32)
            mask_batch = torch.zeros((len(batch), max_len), dtype=torch.long)

            for i, sample in enumerate(batch):
                n = sample["num_samples"]
                wav_batch[i, :n] = torch.from_numpy(sample["waveform"])
                mask_batch[i, :n] = 1

            if args.representation == "last_hidden":
                outputs = model(input_values=wav_batch, attention_mask=mask_batch)
                hidden = outputs.last_hidden_state  # (B, frames, hidden_dim)
                frame_mask = F.interpolate(
                    mask_batch.unsqueeze(1).float(),
                    size=hidden.size(1),
                    mode="nearest",
                ).squeeze(1)
            else:
                conv = model.feature_extractor(wav_batch)  # (B, channels, frames)
                hidden = conv.transpose(1, 2)  # (B, frames, channels)
                raw_lengths = mask_batch.sum(dim=1)
                feat_lengths = model._get_feat_extract_output_lengths(raw_lengths).long()

            for i, sample in enumerate(batch):
                if args.representation == "last_hidden":
                    valid_frames = int(frame_mask[i].sum().item())
                    valid_frames = max(1, min(valid_frames, hidden.size(1)))
                else:
                    valid_frames = int(feat_lengths[i].item())
                    valid_frames = max(1, min(valid_frames, hidden.size(1)))

                feat = hidden[i, :valid_frames, :].transpose(0, 1).cpu().numpy()  # (hidden_dim, frames)
                norm_map = feature_to_norm_map(
                    feat,
                    image_height=args.image_height,
                    image_width=args.image_width,
                    gamma=args.gamma,
                    render_mode=args.render_mode,
                )
                if args.colormap == "gray":
                    image_gray = to_gray_uint8(norm_map)
                    image_rgb = None
                elif args.colormap == "inferno_like":
                    image_gray = None
                    image_rgb = to_inferno_like_uint8(norm_map)
                else:
                    image_gray = None
                    image_rgb = to_magma_like_uint8(norm_map)

                meta = sample["meta"]
                stem = (
                    f"id{meta['id']}_spk{meta['speaker_id']}_"
                    f"{meta['accent_label']}_{meta['emotion_name']}_"
                    f"{Path(meta['source_file']).stem}.png"
                )
                out_path = out_dir / stem
                if image_rgb is not None:
                    save_png_rgb(out_path, image_rgb)
                else:
                    save_png_gray(out_path, image_gray)

                exported.append(
                    {
                        "image_path": str(out_path),
                        "source_file": meta["source_file"],
                        "accent_label": meta["accent_label"],
                        "emotion_name": meta["emotion_name"],
                        "feature_shape": [int(norm_map.shape[0]), int(norm_map.shape[1])],
                        "colormap": args.colormap,
                        "render_mode": args.render_mode,
                        "representation": args.representation,
                    }
                )

    print("[5/5] writing index file ...")
    index_path = out_dir / "wavlm_spectrogram_index.json"
    index_path.write_text(json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"done, images: {len(exported)}")
    print(f"output dir: {out_dir}")
    print(f"index: {index_path}")


if __name__ == "__main__":
    main()
