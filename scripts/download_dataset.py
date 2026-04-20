#!/usr/bin/env python3
"""
scripts/download_dataset.py
Download HAM10000 dataset from Kaggle or HuggingFace.

Usage:
    # From Kaggle (requires kaggle API key)
    python scripts/download_dataset.py --source kaggle

    # From HuggingFace
    python scripts/download_dataset.py --source huggingface
"""
import argparse
import os
import subprocess
import zipfile
from pathlib import Path

DATA_ROOT = Path("data/HAM10000")


def download_from_kaggle():
    print("Downloading HAM10000 from Kaggle...")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "kaggle", "datasets", "download",
        "-d", "kmader/skin-lesion-analysis-toward-melanoma-detection",
        "-p", str(DATA_ROOT), "--unzip"
    ], check=True)
    print(f"Dataset downloaded to {DATA_ROOT}")


def download_from_huggingface():
    from huggingface_hub import snapshot_download
    print("Downloading HAM10000 from HuggingFace...")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="marmal88/skin_cancer",
        repo_type="dataset",
        local_dir=str(DATA_ROOT),
    )
    print(f"Dataset downloaded to {DATA_ROOT}")


def verify_dataset():
    meta = DATA_ROOT / "HAM10000_metadata.csv"
    img_dir = DATA_ROOT / "images"
    if not meta.exists():
        print(f"ERROR: Metadata CSV not found at {meta}")
        return False
    if not img_dir.exists():
        print(f"ERROR: Images directory not found at {img_dir}")
        return False
    n_images = len(list(img_dir.glob("*.jpg")))
    print(f"Verification OK — {n_images} images found")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["kaggle", "huggingface"], default="huggingface")
    args = parser.parse_args()

    if args.source == "kaggle":
        download_from_kaggle()
    else:
        download_from_huggingface()

    verify_dataset()
