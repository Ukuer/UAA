from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import torch


def torch_load_cpu(path: str):
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(checkpoint_path, map_location="cpu")


def extract_state_dict(checkpoint: Any, preferred_keys=("state_dict", "model", "backbone")) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Expected a state dict or mapping checkpoint, got {type(checkpoint).__name__}")
    for key in preferred_keys:
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return value
    if checkpoint and all(isinstance(k, str) for k in checkpoint):
        return checkpoint
    raise KeyError(f"No state dict found; available top-level keys: {list(checkpoint.keys())}")


def clean_state_dict(state_dict: Mapping[str, torch.Tensor]) -> OrderedDict:
    return OrderedDict((k.removeprefix("module."), v) for k, v in state_dict.items())


def load_module_weights(module: torch.nn.Module, path: str, *, strict: bool = True) -> None:
    state = extract_state_dict(torch_load_cpu(path), preferred_keys=("state_dict", "model", "backbone"))
    module.load_state_dict(clean_state_dict(state), strict=strict)
