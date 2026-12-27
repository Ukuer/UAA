#!/usr/bin/env python3
"""Train baseline, UAA, or a configured ablation."""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data.dataset import PalmDataset, build_transform
from models.backbones import get_backbone
from models.losses import ArcFace
from uaa import UAA
from utils.callbacks import CheckpointManager, unwrap
from utils.checkpoint import torch_load_cpu
from utils.config import load_config, validate_config, with_overrides
from utils.distributed import cleanup_distributed, setup_distributed
from utils.logging import AverageMeter, init_logging


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/uaa.py")
    parser.add_argument("--resume", help="Combined checkpoint written by this train.py")
    parser.add_argument("--output", help="Override the config output directory")
    parser.add_argument("--num-epochs", type=int, help="Override the configured schedule")
    parser.add_argument("--batch-size", type=int, help="Per-process batch size override")
    parser.add_argument("--workers", type=int, help="DataLoader worker override")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    with_overrides(
        cfg,
        output=args.output,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    validate_config(cfg)
    rank, local_rank, world_size, device, distributed = setup_distributed()
    seed_everything(cfg.seed + rank)
    if rank == 0:
        os.makedirs(cfg.output, exist_ok=True)
    if distributed:
        dist.barrier()
    logger = init_logging(cfg.output, rank)
    logger.info(
        "Config: %s",
        json.dumps(cfg.__dict__, default=lambda x: x.__dict__, sort_keys=True),
    )

    dataset = PalmDataset(cfg.data_root, transform=build_transform(cfg.image_size))
    num_classes = len(dataset.classes)
    if num_classes < 2:
        raise RuntimeError(f"Training dataset needs at least two identity folders: {cfg.data_root}")
    if cfg.num_classes is not None and cfg.num_classes != num_classes:
        raise ValueError(
            f"cfg.num_classes={cfg.num_classes}, but {cfg.data_root} contains {num_classes} classes"
        )
    cfg.num_classes = num_classes
    sampler = DistributedSampler(dataset, shuffle=True, seed=cfg.seed) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=cfg.workers > 0,
    )
    if len(loader) == 0:
        raise RuntimeError("Training loader has zero batches; increase data or reduce batch size")

    baseline = get_backbone(
        cfg.backbone,
        num_features=cfg.embedding_size,
        use_se=cfg.use_se,
    ).to(device)
    header_base = ArcFace(
        cfg.embedding_size,
        num_classes,
        s=cfg.arcface_scale,
        m=cfg.arcface_margin,
    ).to(device)
    backbone = (
        DistributedDataParallel(
            baseline,
            broadcast_buffers=False,
            device_ids=[local_rank] if device.type == "cuda" else None,
        )
        if distributed
        else baseline
    )
    header = (
        DistributedDataParallel(
            header_base,
            broadcast_buffers=False,
            device_ids=[local_rank] if device.type == "cuda" else None,
        )
        if distributed
        else header_base
    )
    scaled_lr = (
        cfg.lr
        / cfg.reference_batch_size
        * cfg.batch_size
        * world_size
        * cfg.lr_multiplier
    )
    optimizer = torch.optim.SGD(
        [{"params": backbone.parameters()}, {"params": header.parameters()}],
        lr=scaled_lr,
        momentum=cfg.optimizer_momentum,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.num_epochs, eta_min=0.0
    )
    start_epoch = 0
    resume_path = args.resume or cfg.resume or None
    if resume_path:
        checkpoint = torch_load_cpu(resume_path)
        saved_epochs = int(checkpoint.get("config", {}).get("num_epochs", cfg.num_epochs))
        if saved_epochs != cfg.num_epochs:
            raise ValueError("Resume requires the same num_epochs so scheduler state remains valid")
        if "T_max" not in checkpoint["scheduler"]:
            raise ValueError("Cannot resume a non-cosine learning-rate schedule")
        unwrap(backbone).load_state_dict(checkpoint["backbone"], strict=True)
        unwrap(header).load_state_dict(checkpoint["header"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"])
        logger.info("Resumed from %s after %d epochs", resume_path, start_epoch)
    if start_epoch >= cfg.num_epochs:
        raise ValueError("Checkpoint has already completed the configured schedule")

    augmentor = UAA.from_config(cfg, device) if cfg.augmentation.enabled else None
    logger.info(
        "Backbone=%s classes=%d steps/epoch=%d total_batch=%d lr=%.6f augmentation=%s",
        cfg.backbone,
        num_classes,
        len(loader),
        cfg.batch_size * world_size,
        scaled_lr,
        "off" if augmentor is None else cfg.augmentation,
    )
    criterion = CrossEntropyLoss()
    checkpoints = CheckpointManager(cfg.output, cfg)
    meter = AverageMeter()
    global_step = start_epoch * len(loader)
    total_steps = cfg.num_epochs * len(loader)
    training_start = time.time()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    for epoch in range(start_epoch, cfg.num_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        meter.reset()
        epoch_start = time.time()
        for images, labels in loader:
            global_step += 1
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            use_uaa = augmentor is not None and epoch >= cfg.augmentation_start_epoch
            if use_uaa:
                backbone.eval()
                backbone.requires_grad_(False)
                header.eval()
                header.requires_grad_(False)
                images, labels = augmentor(
                    images, labels, backbone=backbone, classifier=header
                )
            backbone.train()
            backbone.requires_grad_(True)
            header.train()
            header.requires_grad_(True)

            optimizer.zero_grad(set_to_none=True)
            features = F.normalize(backbone(images))
            logits = header(features, labels)
            loss = criterion(logits, labels)
            loss.backward()
            if cfg.gradient_clip > 0:
                clip_grad_norm_(backbone.parameters(), max_norm=cfg.gradient_clip, norm_type=2)
            optimizer.step()
            meter.update(loss.item(), len(images))
            if rank == 0 and global_step % cfg.log_every == 0:
                logger.info(
                    "epoch=%d/%d step=%d/%d loss=%.4f lr=%.6g elapsed=%.1fs",
                    epoch + 1,
                    cfg.num_epochs,
                    global_step,
                    total_steps,
                    meter.avg,
                    optimizer.param_groups[0]["lr"],
                    time.time() - epoch_start,
                )
        scheduler.step()
        completed_epoch = epoch + 1
        if rank == 0:
            logger.info(
                "epoch=%d complete loss=%.4f epoch_time=%.1fs",
                completed_epoch,
                meter.avg,
                time.time() - epoch_start,
            )
            should_save = (
                cfg.save_every > 0
                and completed_epoch % cfg.save_every == 0
                or completed_epoch == cfg.num_epochs
            )
            if should_save:
                path = checkpoints.save(
                    completed_epoch,
                    backbone,
                    header,
                    optimizer,
                    scheduler,
                    final=completed_epoch == cfg.num_epochs,
                )
                logger.info("Saved checkpoint %s", path)
        if distributed:
            dist.barrier()

    if rank == 0 and augmentor is not None and cfg.augmentation.record:
        augmentor.save(os.path.join(cfg.output, "augmentation_record.pth"))
    logger.info("Training finished in %.1fs", time.time() - training_start)
    cleanup_distributed(distributed)

if __name__ == "__main__":
    main()
