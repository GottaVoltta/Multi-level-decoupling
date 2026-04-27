from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio
import yaml
from datasets import Audio, Dataset, DatasetDict, load_dataset


STANDARD_EMOTION_LIMITS = {
    "Anger": 14,
    "Disgust": 14,
    "Fear": 14,
    "Happy": 14,
    "Neutral": 12,
    "Sad": 14,
}

PARTIAL_76_EMOTION_LIMITS = {
    "Anger": 13,
    "Disgust": 13,
    "Fear": 13,
    "Happy": 13,
    "Neutral": 11,
    "Sad": 13,
}

PARTIAL_81_CAUCASIAN_LIMITS = {
    "Anger": 14,
    "Disgust": 14,
    "Fear": 14,
    "Happy": 14,
    "Neutral": 11,
    "Sad": 14,
}

PAPER_1715_SPEAKER_PLAN: dict[int, dict[str, Any]] = {
    # African American: 8 speakers, 650 samples, 6 male + 2 female.
    1005: {"accent": "african_american", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1007: {"accent": "african_american", "sex": "Female", "limits": PARTIAL_76_EMOTION_LIMITS},
    1015: {"accent": "african_american", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1029: {"accent": "african_american", "sex": "Female", "limits": STANDARD_EMOTION_LIMITS},
    1032: {"accent": "african_american", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1036: {"accent": "african_american", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1038: {"accent": "african_american", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1039: {"accent": "african_american", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    # Asian: 6 speakers, 492 samples, 4 male + 2 female.
    1045: {"accent": "asian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1072: {"accent": "asian", "sex": "Female", "limits": STANDARD_EMOTION_LIMITS},
    1081: {"accent": "asian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1085: {"accent": "asian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1090: {"accent": "asian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1091: {"accent": "asian", "sex": "Female", "limits": STANDARD_EMOTION_LIMITS},
    # Caucasian: 7 speakers, 573 samples, 5 male + 2 female.
    1001: {"accent": "caucasian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1002: {"accent": "caucasian", "sex": "Female", "limits": PARTIAL_81_CAUCASIAN_LIMITS},
    1003: {"accent": "caucasian", "sex": "Female", "limits": STANDARD_EMOTION_LIMITS},
    1011: {"accent": "caucasian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1014: {"accent": "caucasian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1016: {"accent": "caucasian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
    1017: {"accent": "caucasian", "sex": "Male", "limits": STANDARD_EMOTION_LIMITS},
}


def load_demographics(path: Path) -> dict[int, dict[str, str]]:
    """Load CREMA-D demographics mapping.

    Returns:
        dict: speaker_id -> {"race": str, "ethnicity": str, "sex": str, "age": str}
    """
    mapping: dict[int, dict[str, str]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = int(str(row["ActorID"]).strip())
            mapping[sid] = {
                "race": str(row.get("Race", "")).strip(),
                "ethnicity": str(row.get("Ethnicity", "")).strip(),
                "sex": str(row.get("Sex", "")).strip(),
                "age": str(row.get("Age", "")).strip(),
            }
    return mapping


def parse_speaker_id(filename: str) -> int:
    match = re.match(r"^(\d+)_", filename)
    if match is None:
        return -1
    return int(match.group(1))


def race_to_accent_label(race: str) -> str | None:
    race_norm = race.strip().lower()
    mapping = {
        "african american": "african_american",
        "asian": "asian",
        "caucasian": "caucasian",
    }
    return mapping.get(race_norm)


def decode_and_resample(audio_blob: dict[str, Any], target_sr: int) -> tuple[torch.Tensor, int]:
    """Decode bytes and resample.

    Returns:
        waveform: torch.Tensor, shape: (num_samples,)
        sample_rate: int
    """
    audio_bytes = audio_blob.get("bytes")
    if not audio_bytes:
        return torch.zeros(1, dtype=torch.float32), target_sr

    np_audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(np_audio.T)  # (channels, time)

    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr

    waveform = waveform.squeeze(0).contiguous()  # (time,)
    if waveform.numel() == 0:
        waveform = torch.zeros(1, dtype=torch.float32)

    return waveform, sr


def build_records(
    ds: Dataset,
    demographics: dict[int, dict[str, str]],
    class_map: dict[str, int],
    out_audio_dir: Path | None,
    target_sr: int,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Build records with accent labels.

    Output record keys:
        id, source_file, speaker_id, emotion_id, emotion_name,
        accent_label, accent_id, race, ethnicity, sex, age,
        sample_rate, num_samples, audio_path
    """
    records: list[dict[str, Any]] = []

    limit = len(ds) if max_samples is None else min(len(ds), max_samples)
    for idx in range(limit):
        item = ds[idx]
        audio_blob = dict(item["audio"])
        source_file = str(audio_blob.get("path", ""))
        speaker_id = parse_speaker_id(source_file)
        if speaker_id < 0:
            continue

        demo = demographics.get(speaker_id)
        if demo is None:
            continue

        accent_label = race_to_accent_label(demo.get("race", ""))
        if accent_label is None:
            continue

        emotion_id = int(item["label"])
        emotion_name = str(ds.features["label"].names[emotion_id])

        waveform, sr = decode_and_resample(audio_blob=audio_blob, target_sr=target_sr)

        audio_path = ""
        if out_audio_dir is not None:
            out_audio_dir.mkdir(parents=True, exist_ok=True)
            speaker_dir = out_audio_dir / str(speaker_id)
            speaker_dir.mkdir(parents=True, exist_ok=True)
            out_name = Path(source_file).name
            out_path = speaker_dir / out_name
            sf.write(out_path, waveform.numpy(), sr)
            audio_path = str(out_path.resolve())

        records.append(
            {
                "id": idx,
                "source_file": source_file,
                "speaker_id": speaker_id,
                "emotion_id": emotion_id,
                "emotion_name": emotion_name,
                "accent_label": accent_label,
                "accent_id": class_map[accent_label],
                "race": demo.get("race", ""),
                "ethnicity": demo.get("ethnicity", ""),
                "sex": demo.get("sex", ""),
                "age": demo.get("age", ""),
                "sample_rate": sr,
                "num_samples": int(waveform.numel()),
                "audio_path": audio_path,
            }
        )

    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_mapping_yaml(path: Path, records: list[dict[str, Any]]) -> None:
    speaker_to_accent: dict[int, int] = {}
    for row in records:
        speaker_to_accent[int(row["speaker_id"])] = int(row["accent_id"])

    out = {str(k): int(v) for k, v in sorted(speaker_to_accent.items())}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=True)


def build_balanced_subset(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Build balanced subset by (accent_label, emotion_name)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[(str(row["accent_label"]), str(row["emotion_name"]))].append(row)

    min_size = min(len(v) for v in groups.values())
    rng = random.Random(seed)

    balanced: list[dict[str, Any]] = []
    for key in sorted(groups.keys()):
        cur = groups[key]
        rng.shuffle(cur)
        balanced.extend(cur[:min_size])

    balanced.sort(key=lambda x: (x["accent_id"], x["emotion_id"], x["speaker_id"], x["source_file"]))
    return balanced


def build_balanced_by_accent(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Build balanced subset by accent only."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[str(row["accent_label"])].append(row)

    min_size = min(len(v) for v in groups.values())
    rng = random.Random(seed)

    balanced: list[dict[str, Any]] = []
    for accent in sorted(groups.keys()):
        cur = groups[accent]
        rng.shuffle(cur)
        balanced.extend(cur[:min_size])

    balanced.sort(key=lambda x: (x["accent_id"], x["emotion_id"], x["speaker_id"], x["source_file"]))
    return balanced


def build_paper_1715_subset(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the paper-matched 1715-sample subset described in section 3.1.

    The thesis text specifies:
        - 21 speakers total
        - 650 African American samples
        - 492 Asian samples
        - 573 Caucasian samples

    Since the paper text does not publish speaker IDs, we use a deterministic speaker
    plan that matches the reported accent counts and the gender balance described in
    the cited experimental setup. Sampling is deterministic via source_file sorting.
    """
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        speaker_id = int(row["speaker_id"])
        emotion_name = str(row["emotion_name"])
        grouped[(speaker_id, emotion_name)].append(row)

    selected: list[dict[str, Any]] = []
    for speaker_id, plan in sorted(PAPER_1715_SPEAKER_PLAN.items()):
        limits = dict(plan["limits"])
        for emotion_name, limit in limits.items():
            candidates = grouped.get((speaker_id, emotion_name), [])
            candidates = sorted(candidates, key=lambda x: str(x["source_file"]))
            if len(candidates) < limit:
                raise RuntimeError(
                    f"Speaker {speaker_id} emotion {emotion_name} has {len(candidates)} samples, expected at least {limit}."
                )
            selected.extend(candidates[:limit])

    selected.sort(key=lambda x: (x["accent_id"], x["emotion_id"], x["speaker_id"], x["source_file"]))
    return selected


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_accent: dict[str, int] = defaultdict(int)
    by_emotion: dict[str, int] = defaultdict(int)
    by_pair: dict[str, int] = defaultdict(int)

    for row in records:
        a = str(row["accent_label"])
        e = str(row["emotion_name"])
        by_accent[a] += 1
        by_emotion[e] += 1
        by_pair[f"{a}|{e}"] += 1

    return {
        "num_samples": len(records),
        "num_speakers": len({int(row["speaker_id"]) for row in records}),
        "by_accent": dict(sorted(by_accent.items())),
        "by_emotion": dict(sorted(by_emotion.items())),
        "by_accent_emotion": dict(sorted(by_pair.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare accent-labeled speech data (CREMA-D paper-compatible)")
    parser.add_argument("--cache_dir", type=str, default="./data", help="HF datasets cache dir")
    parser.add_argument("--split", type=str, default="train", help="dataset split")
    parser.add_argument("--demographics_csv", type=str, default="./data/VideoDemographics.csv", help="path to VideoDemographics.csv")
    parser.add_argument("--out_dir", type=str, default="./data/accent_cremad", help="output directory")
    parser.add_argument("--target_sr", type=int, default=16000, help="target sample rate")
    parser.add_argument("--export_audio", action="store_true", help="export decoded wav files")
    parser.add_argument("--max_samples", type=int, default=None, help="optional sample cap")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    out_dir = Path(args.out_dir).resolve()
    manifests_dir = out_dir / "manifests"
    audio_dir = out_dir / "audio" if args.export_audio else None

    demographics_path = Path(args.demographics_csv).resolve()
    if not demographics_path.exists():
        raise FileNotFoundError(f"Demographics CSV not found: {demographics_path}")

    print("[1/4] Loading CREMA-D (mteb/crema-d) ...")
    ds_raw = load_dataset("mteb/crema-d", cache_dir=args.cache_dir)
    if isinstance(ds_raw, DatasetDict):
        if args.split not in ds_raw:
            raise ValueError(f"split={args.split} not found, available={list(ds_raw.keys())}")
        ds = ds_raw[args.split]
    else:
        ds = ds_raw
    ds = ds.cast_column("audio", Audio(decode=False))

    print("[2/4] Loading demographics and mapping accents ...")
    demographics = load_demographics(demographics_path)
    class_map = {
        "african_american": 0,
        "asian": 1,
        "caucasian": 2,
    }

    records = build_records(
        ds=ds,
        demographics=demographics,
        class_map=class_map,
        out_audio_dir=audio_dir,
        target_sr=args.target_sr,
        max_samples=args.max_samples,
    )

    if len(records) == 0:
        raise RuntimeError("No records prepared. Check dataset and demographics mapping.")

    print("[3/4] Building balanced subsets and manifests ...")
    balanced = build_balanced_subset(records, seed=args.seed)
    balanced_accent = build_balanced_by_accent(records, seed=args.seed)
    paper_1715 = build_paper_1715_subset(records)

    full_jsonl = manifests_dir / "cremad_accent_full.jsonl"
    balanced_jsonl = manifests_dir / "cremad_accent_balanced.jsonl"
    balanced_accent_jsonl = manifests_dir / "cremad_accent_balanced_by_accent.jsonl"
    paper_1715_jsonl = manifests_dir / "cremad_accent_paper_1715.jsonl"
    write_jsonl(full_jsonl, records)
    write_jsonl(balanced_jsonl, balanced)
    write_jsonl(balanced_accent_jsonl, balanced_accent)
    write_jsonl(paper_1715_jsonl, paper_1715)

    mapping_yaml = manifests_dir / "speaker_to_accent_id.yaml"
    write_mapping_yaml(mapping_yaml, records)
    paper_mapping_yaml = manifests_dir / "speaker_to_accent_id_paper_1715.yaml"
    write_mapping_yaml(paper_mapping_yaml, paper_1715)

    stats = {
        "full": summarize(records),
        "balanced": summarize(balanced),
        "balanced_by_accent": summarize(balanced_accent),
        "paper_1715": summarize(paper_1715),
        "class_map": class_map,
    }
    stats_path = manifests_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[4/4] Done.")
    print(f"full manifest:     {full_jsonl}")
    print(f"balanced manifest: {balanced_jsonl}")
    print(f"accent-balanced:   {balanced_accent_jsonl}")
    print(f"paper-1715:        {paper_1715_jsonl}")
    print(f"mapping yaml:      {mapping_yaml}")
    print(f"paper mapping:     {paper_mapping_yaml}")
    print(f"stats:             {stats_path}")
    print("\nSummary(full):")
    print(json.dumps(stats["full"], ensure_ascii=False, indent=2))
    print("\nSummary(balanced):")
    print(json.dumps(stats["balanced"], ensure_ascii=False, indent=2))
    print("\nSummary(balanced_by_accent):")
    print(json.dumps(stats["balanced_by_accent"], ensure_ascii=False, indent=2))
    print("\nSummary(paper_1715):")
    print(json.dumps(stats["paper_1715"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
