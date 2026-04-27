from __future__ import annotations

import argparse
import io
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download


def _load_model_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        content = yaml.safe_load(f) or {}
    models = content.get("models")
    if not isinstance(models, dict):
        raise ValueError(f"Invalid config: {config_path} does not contain 'models' map.")
    return models


def _select_download_id(meta: dict[str, Any]) -> str:
    primary_source = str(meta.get("primary_source", "")).lower()
    model_id = str(meta.get("model_id", "")).strip()
    mirror_id = str(meta.get("mirror_model_id", "")).strip()

    if primary_source == "modelscope" and mirror_id:
        # Prefer Hugging Face mirror for local folder download consistency.
        return mirror_id
    if model_id:
        return model_id
    raise ValueError("Missing model_id in config.")


def _download_hf_model(repo_id: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    out_dir = snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
    )
    return Path(out_dir)


def _download_ecapa_via_speechbrain(model_id: str, local_dir: Path) -> Path:
    from speechbrain.inference.speaker import EncoderClassifier

    local_dir.mkdir(parents=True, exist_ok=True)
    # SpeechBrain downloader creates hyperparams/checkpoint files under savedir.
    _ = EncoderClassifier.from_hparams(
        source=model_id,
        savedir=str(local_dir),
        run_opts={"device": "cpu"},
    )
    return local_dir


def _load_cremad_waveform(cache_dir: Path, sample_index: int = 0) -> tuple[torch.Tensor, int, int]:
    ds = load_dataset("mteb/crema-d", cache_dir=str(cache_dir))
    train_ds = ds["train"].cast_column("audio", Audio(decode=False))
    item = train_ds[sample_index]
    audio_blob = item["audio"]
    audio_bytes = audio_blob.get("bytes")
    if not audio_bytes:
        raise RuntimeError("CREMA-D sample has empty audio bytes.")

    # Read WAV from bytes via soundfile to avoid torchcodec/ffmpeg dependency.
    np_audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(np_audio.T)  # (channels, time)
    if waveform.ndim != 2:
        raise RuntimeError(f"Unexpected waveform shape after decode: {tuple(waveform.shape)}")

    # Use mono waveform for all backbones.
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    target_sr = 16000
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr

    # Keep at most 8s for a quick smoke test.
    max_len = sr * 8
    waveform = waveform[:, :max_len]
    label = int(item["label"])
    return waveform, sr, label


def _check_wavlm(local_dir: Path, waveform: torch.Tensor, sr: int) -> dict[str, Any]:
    from transformers import AutoFeatureExtractor, WavLMModel

    feature_extractor = AutoFeatureExtractor.from_pretrained(str(local_dir))
    model = WavLMModel.from_pretrained(str(local_dir))
    model.eval()

    with torch.no_grad():
        inputs = feature_extractor(
            waveform.squeeze(0).cpu().numpy(),
            sampling_rate=sr,
            return_tensors="pt",
        )
        outputs = model(**inputs)

    return {
        "ok": True,
        "last_hidden_state_shape": list(outputs.last_hidden_state.shape),
    }


def _check_ecapa(local_dir: Path, waveform: torch.Tensor) -> dict[str, Any]:
    from speechbrain.inference.speaker import EncoderClassifier

    classifier = EncoderClassifier.from_hparams(
        source=str(local_dir),
        savedir=str(local_dir),
        run_opts={"device": "cpu"},
    )
    classifier.eval()

    with torch.no_grad():
        # speechbrain expects [batch, time]
        emb = classifier.encode_batch(waveform)

    return {
        "ok": True,
        "embedding_shape": list(emb.shape),
    }


def _check_emotion2vec(local_dir: Path, waveform: torch.Tensor, sr: int, candidates: list[str]) -> dict[str, Any]:
    from funasr import AutoModel

    errors: list[str] = []
    tried: list[str] = []
    refs = [str(local_dir)] + [x for x in candidates if x]
    wav_np = waveform.squeeze(0).cpu().numpy().astype(np.float32)

    for ref in refs:
        if ref in tried:
            continue
        tried.append(ref)
        try:
            model = AutoModel(model=ref, device="cpu", disable_update=True)
            if hasattr(model, "generate"):
                res = model.generate(
                    input=wav_np,
                    fs=sr,
                    granularity="utterance",
                    extract_embedding=False,
                )
            else:
                res = model(
                    input=wav_np,
                    fs=sr,
                    granularity="utterance",
                    extract_embedding=False,
                )
            preview = str(res)
            if len(preview) > 240:
                preview = preview[:240] + "..."
            return {
                "ok": True,
                "loaded_from": ref,
                "result_preview": preview,
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"[{ref}] {type(exc).__name__}: {exc}")

    return {
        "ok": False,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained models and run CREMA-D usability checks.")
    parser.add_argument("--config", default="./pretrained/pretrained_models.yaml", help="Model registry yaml path.")
    parser.add_argument("--cache_dir", default="./data", help="Dataset cache directory.")
    parser.add_argument("--sample_index", type=int, default=0, help="CREMA-D sample index used for smoke test.")
    parser.add_argument(
        "--report_path",
        default="./pretrained/model_check_report.json",
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    report_path = Path(args.report_path).resolve()
    cache_dir = Path(args.cache_dir).resolve()

    models = _load_model_config(config_path)
    report: dict[str, Any] = {
        "config_path": str(config_path),
        "models": {},
        "checks": {},
    }

    print("=== Step 1/3: Download Models ===")
    for name, meta_raw in models.items():
        meta = dict(meta_raw or {})
        local_dir = Path(str(meta.get("local_dir", f"pretrained/{name}"))).resolve()
        repo_id = _select_download_id(meta)
        print(f"[download] {name}: {repo_id} -> {local_dir}")

        try:
            if name == "ecapa_tdnn":
                source_id = str(meta.get("model_id", repo_id))
                out_dir = _download_ecapa_via_speechbrain(model_id=source_id, local_dir=local_dir)
            else:
                out_dir = _download_hf_model(repo_id=repo_id, local_dir=local_dir)
            report["models"][name] = {
                "ok": True,
                "repo_id": repo_id,
                "local_dir": str(out_dir),
            }
        except Exception as exc:  # noqa: BLE001
            report["models"][name] = {
                "ok": False,
                "repo_id": repo_id,
                "local_dir": str(local_dir),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }

    print("=== Step 2/3: Prepare CREMA-D Sample ===")
    waveform, sr, label = _load_cremad_waveform(cache_dir=cache_dir, sample_index=args.sample_index)
    report["sample"] = {
        "sample_index": args.sample_index,
        "label_id": label,
        "sample_rate": sr,
        "waveform_shape": list(waveform.shape),
    }
    print(f"[sample] index={args.sample_index}, label={label}, sr={sr}, shape={tuple(waveform.shape)}")

    print("=== Step 3/3: Run Model Checks ===")
    # WavLM
    wavlm_dir = Path(models["wavlm"]["local_dir"]).resolve()
    try:
        report["checks"]["wavlm"] = _check_wavlm(wavlm_dir, waveform, sr)
        print(f"[check] wavlm ok: {report['checks']['wavlm']}")
    except Exception as exc:  # noqa: BLE001
        report["checks"]["wavlm"] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        print(f"[check] wavlm failed: {exc}")

    # ECAPA-TDNN
    ecapa_dir = Path(models["ecapa_tdnn"]["local_dir"]).resolve()
    try:
        report["checks"]["ecapa_tdnn"] = _check_ecapa(ecapa_dir, waveform)
        print(f"[check] ecapa_tdnn ok: {report['checks']['ecapa_tdnn']}")
    except Exception as exc:  # noqa: BLE001
        report["checks"]["ecapa_tdnn"] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        print(f"[check] ecapa_tdnn failed: {exc}")

    # Emotion2Vec
    emo_meta = models["emotion2vec"]
    emo_dir = Path(emo_meta["local_dir"]).resolve()
    emo_candidates = [
        str(emo_meta.get("model_id", "")).strip(),
        str(emo_meta.get("mirror_model_id", "")).strip(),
    ]
    try:
        report["checks"]["emotion2vec"] = _check_emotion2vec(emo_dir, waveform, sr, emo_candidates)
        if report["checks"]["emotion2vec"].get("ok"):
            print(f"[check] emotion2vec ok: {report['checks']['emotion2vec']}")
        else:
            print("[check] emotion2vec failed with all candidates.")
    except Exception as exc:  # noqa: BLE001
        report["checks"]["emotion2vec"] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        print(f"[check] emotion2vec failed: {exc}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== Done. Report saved to: {report_path} ===")

    all_ok = all(v.get("ok") for v in report.get("checks", {}).values())
    if not all_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
