#!/usr/bin/env python3
"""Visualize original, geometric, textural, and unified palmprint augmentation."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import save_image

from data.dataset import build_transform
from models.backbones import get_backbone
from models.losses import ArcFace
from uaa import UAA
from utils.checkpoint import clean_state_dict, extract_state_dict, torch_load_cpu
from utils.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Palmprint ROI image")
    parser.add_argument("--checkpoint", required=True, help="Combined training checkpoint with backbone and ArcFace head")
    parser.add_argument("--config", default="configs/uaa.py")
    parser.add_argument("--output", default="outputs/augmentation_comparison.png")
    parser.add_argument("--label", type=int, help="Condition label; default: model prediction on the original")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-individual", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def predict_label(backbone, header, images):
    embeddings = F.normalize(backbone(images), dim=1)
    prototypes = F.normalize(header.kernel, dim=0)
    return (embeddings @ prototypes).argmax(dim=1)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    cfg = load_config(args.config)

    checkpoint = torch_load_cpu(args.checkpoint)
    backbone_state = clean_state_dict(
        extract_state_dict(checkpoint, preferred_keys=("backbone", "state_dict", "model"))
    )
    if not isinstance(checkpoint, dict) or "header" not in checkpoint:
        raise KeyError("demo.py needs a combined checkpoint containing 'backbone' and 'header'")
    header_state = clean_state_dict(checkpoint["header"])
    num_classes = int(header_state["kernel"].shape[1])
    backbone = get_backbone(
        cfg.backbone, num_features=cfg.embedding_size, use_se=cfg.use_se
    ).to(device)
    header = ArcFace(
        cfg.embedding_size, num_classes, s=cfg.arcface_scale, m=cfg.arcface_margin
    ).to(device)
    backbone.load_state_dict(backbone_state, strict=True)
    header.load_state_dict(header_state, strict=True)
    backbone.eval().requires_grad_(False)
    header.eval().requires_grad_(False)

    image = Image.open(args.image).convert("RGB")
    original = build_transform(cfg.image_size)(image).unsqueeze(0).to(device)
    prediction = int(predict_label(backbone, header, original).item())
    label_value = prediction if args.label is None else args.label
    labels = torch.tensor([label_value], dtype=torch.long, device=device)
    if not 0 <= label_value < num_classes:
        raise ValueError(f"label must be in [0, {num_classes - 1}], got {label_value}")

    augmentor = UAA.from_config(cfg, device)
    if augmentor.geometric_module is None or augmentor.textural_module is None:
        raise RuntimeError("demo.py requires both geometric and textural augmentation; use configs/uaa.py")
    geometric = augmentor.apply_geometric(
        original, labels, backbone=backbone, classifier=header
    )
    textural = augmentor.apply_textural(
        original, labels, backbone=backbone, classifier=header
    )
    # Keep the standalone texture sample out of the unified panel’s momentum.
    if augmentor.textural_module.momentum is not None:
        augmentor.textural_module.momentum.reset()
    unified = augmentor.apply_textural(
        geometric, labels, backbone=backbone, classifier=header
    )
    panels = [original, geometric, textural, unified]
    pixels = torch.cat([(panel * 0.5 + 0.5).clamp(0.0, 1.0) for panel in panels], dim=0)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(pixels, output, nrow=4, padding=4, pad_value=1.0)
    output.with_suffix(".txt").write_text(
        f"left-to-right: original, geometric, textural, unified\n"
        f"condition label: {label_value}; original prediction: {prediction}; seed: {args.seed}\n",
        encoding="utf-8",
    )
    if args.save_individual:
        for name, pixel in zip(("original", "geometric", "textural", "unified"), pixels):
            save_image(pixel, output.with_name(f"{output.stem}_{name}{output.suffix}"), pad_value=1.0)
    print(f"Saved {output} (original, geometric, textural, unified); label={label_value}")

if __name__ == "__main__":
    main()
