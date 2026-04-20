#!/usr/bin/env python3
"""
scripts/export_model.py
Export trained PyTorch model to ONNX and TorchScript formats.

Usage:
    python scripts/export_model.py --checkpoint models/mobilenetv3_best.pth
"""
import argparse
from pathlib import Path

import torch
import yaml

from training.models.classifier import SkinLesionClassifier


def export_onnx(model, output_path: Path, image_size: int = 224):
    dummy_input = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"ONNX model exported to {output_path}")


def export_torchscript(model, output_path: Path, image_size: int = 224):
    dummy_input = torch.randn(1, 3, image_size, image_size)
    traced = torch.jit.trace(model, dummy_input)
    traced.save(str(output_path))
    print(f"TorchScript model exported to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/mobilenetv3_best.pth")
    parser.add_argument("--config", default="training/config.yaml")
    parser.add_argument("--output-dir", default="models/exported")
    parser.add_argument("--format", choices=["onnx", "torchscript", "both"], default="both")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = SkinLesionClassifier(cfg)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    image_size = cfg["dataset"]["image_size"]

    if args.format in ("onnx", "both"):
        export_onnx(model, output_dir / "skinml.onnx", image_size)

    if args.format in ("torchscript", "both"):
        export_torchscript(model, output_dir / "skinml.pt", image_size)

    print("Export complete.")


if __name__ == "__main__":
    main()
