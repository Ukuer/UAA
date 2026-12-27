#!/usr/bin/env python3
"""Unified palmprint verification and identification evaluation entry point."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import PalmDataset, build_transform
from evaluation import evaluate_identification, evaluate_verification
from models.backbones import get_backbone
from utils.checkpoint import extract_state_dict, clean_state_dict, torch_load_cpu
from utils.config import load_config

PAPER_DATASETS = ("mpd", "xjtu", "bjtu", "tongji", "polyu", "casia")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/uaa.py")
    parser.add_argument("--checkpoint", required=True, help="Recognition backbone or combined training checkpoint")
    parser.add_argument("--data-root", default="datasets/recognition-std/eval")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--datasets", nargs="+", help="Dataset subdirectories (default: all)")
    selection.add_argument(
        "--paper-datasets", dest="datasets", action="store_const", const=PAPER_DATASETS,
        help="Evaluate the six held-out datasets in Tables 2 and 3",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--nfold", type=int, default=2)
    parser.add_argument("--output", help="Write metrics JSON to this path")
    parser.add_argument("--save-features", type=Path, help="Optional directory for normalized feature archives")
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--skip-identification", action="store_true")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def load_model(config_path: str, checkpoint_path: str, device: torch.device):
    cfg = load_config(config_path)
    model = get_backbone(
        cfg.backbone,
        num_features=cfg.embedding_size,
        use_se=cfg.use_se,
    )
    checkpoint = torch_load_cpu(checkpoint_path)
    state = extract_state_dict(checkpoint, preferred_keys=("backbone", "state_dict", "model"))
    model.load_state_dict(clean_state_dict(state), strict=True)
    return cfg, model.to(device).eval()


@torch.inference_mode()
def extract_features(model, dataset, *, device, batch_size, workers):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    grouped = {}
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        features = F.normalize(model(images), p=2, dim=1).cpu().numpy()
        for feature, label in zip(features, labels.tolist()):
            grouped.setdefault(label, []).append(feature)
        total += len(labels)
        print(f"  extracted {total}/{len(dataset)}", end="\r", flush=True)
    print()
    if sorted(grouped) != list(range(len(grouped))):
        raise RuntimeError("ImageFolder labels are not contiguous; dataset may be corrupt")
    return [np.stack(grouped[label]).astype(np.float32) for label in sorted(grouped)]


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    cfg, model = load_model(args.config, args.checkpoint, device)
    if cfg.image_size != 112:
        raise ValueError("The released IR backbones are defined for 112 x 112 inputs")
    data_root = Path(args.data_root)
    dataset_names = args.datasets or sorted(p.name for p in data_root.iterdir() if p.is_dir())
    if not dataset_names:
        raise RuntimeError(f"No evaluation datasets found under {data_root}")
    if args.save_features:
        args.save_features.mkdir(parents=True, exist_ok=True)
    results = {"config": args.config, "checkpoint": args.checkpoint, "datasets": {}}
    for name in dataset_names:
        dataset_path = data_root / name
        if not dataset_path.is_dir():
            raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")
        dataset = PalmDataset(str(dataset_path), transform=build_transform(cfg.image_size))
        print(f"Extracting {name}: {len(dataset)} images, {len(dataset.classes)} identities")
        features = extract_features(
            model, dataset, device=device, batch_size=args.batch_size, workers=args.workers
        )
        metrics = {}
        if not args.skip_verification:
            metrics["verification"] = dict(evaluate_verification(features, nfold=args.nfold))
        if not args.skip_identification:
            metrics["identification"] = dict(evaluate_identification(features))
        results["datasets"][name] = metrics
        if args.save_features:
            archive = {f"features_{i}": array for i, array in enumerate(features)}
            np.savez_compressed(args.save_features / f"{name}.npz", **archive)
            feature_dim = int(features[0].shape[1]) if features else 0
            with (args.save_features / f"{name}.json").open("w", encoding="utf-8") as handle:
                json.dump(
                    {"classes": dataset.classes, "feature_dim": feature_dim},
                    handle,
                    indent=2,
                )
        print(json.dumps(metrics, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)

if __name__ == "__main__":
    main()
