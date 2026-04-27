from __future__ import annotations

import argparse

from datasets import DatasetDict, load_dataset


def download_crema_d(cache_dir: str = "./data", split: str = "train") -> None:
    """Download CREMA-D from Hugging Face and print a short summary."""
    dataset = load_dataset("mteb/crema-d", cache_dir=cache_dir)

    if isinstance(dataset, DatasetDict):
        if split not in dataset:
            raise ValueError(f"Split '{split}' not found. Available: {list(dataset.keys())}")
        ds = dataset[split]
    else:
        ds = dataset

    print("CREMA-D download complete.")
    print(f"Cache directory: {cache_dir}")
    print(f"Split: {split}")
    print(f"Number of samples: {len(ds)}")

    if "label" in ds.features:
        label_feature = ds.features["label"]
        if hasattr(label_feature, "names"):
            print("Labels:", ", ".join(label_feature.names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download CREMA-D dataset")
    parser.add_argument("--cache_dir", default="./data", help="Directory to cache dataset files")
    parser.add_argument("--split", default="train", help="Dataset split to inspect")
    args = parser.parse_args()

    download_crema_d(cache_dir=args.cache_dir, split=args.split)
