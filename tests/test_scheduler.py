import sys

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

import train
from utils.checkpoint import torch_load_cpu


def test_resume_runs_last_epoch_with_cosine_lr(tmp_path, monkeypatch):
    dataset = TensorDataset(torch.eye(4), torch.arange(4))
    dataset.classes = list("abcd")
    monkeypatch.setattr(train, "PalmDataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(train, "get_backbone", lambda *args, **kwargs: nn.Linear(4, 512))
    monkeypatch.setattr(train, "setup_distributed", lambda: (0, 0, 1, torch.device("cpu"), False))
    config = tmp_path / "config.py"
    config.write_text("from copy import deepcopy\nfrom configs.baseline import config\nconfig = deepcopy(config)\nconfig.save_every = 1\n")
    argv = ["train.py", "--config", str(config), "--num-epochs", "2",
            "--batch-size", "4", "--workers", "0", "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    path = tmp_path / "epoch_001.pth"
    first = torch_load_cpu(path)
    assert first["epoch"] == 1
    group = first["optimizer"]["param_groups"][0]
    assert group["lr"] == pytest.approx(group["initial_lr"] / 2)
    monkeypatch.setattr(sys, "argv", argv + ["--resume", str(path), "--output", str(tmp_path / "resume")])
    train.main()
    final = torch_load_cpu(tmp_path / "resume/final.pth")
    assert final["epoch"] == final["scheduler"]["last_epoch"] == 2
    assert final["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.0)
    assert final["optimizer"]["param_groups"][0]["weight_decay"] == group["weight_decay"]
    assert not torch.equal(first["backbone"]["weight"], final["backbone"]["weight"])
