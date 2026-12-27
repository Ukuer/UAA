from dataclasses import asdict
from pathlib import Path

import torch


def unwrap(model):
    return model.module if hasattr(model, "module") else model


class CheckpointManager:
    def __init__(self, output: str, cfg):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg

    def save(self, epoch: int, backbone, header, optimizer, scheduler, *, final: bool = False):
        checkpoint = {
            "epoch": epoch,
            "backbone": unwrap(backbone).state_dict(),
            "header": unwrap(header).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": asdict(self.cfg),
        }
        path = self.output / ("final.pth" if final else f"epoch_{epoch:03d}.pth")
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)
        raw_path = (
            self.output / "final_backbone.pth"
            if final
            else self.output / f"epoch_{epoch:03d}_backbone.pth"
        )
        temporary_raw = raw_path.with_suffix(raw_path.suffix + ".tmp")
        torch.save(unwrap(backbone).state_dict(), temporary_raw)
        temporary_raw.replace(raw_path)
        return path
