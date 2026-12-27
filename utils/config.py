import importlib.util
from pathlib import Path
from typing import Any

from configs.default import Config


def load_config(path: str) -> Config:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    spec = importlib.util.spec_from_file_location("_uaa_experiment_config", config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import config: {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "config") or not isinstance(module.config, Config):
        raise TypeError(f"{config_path} must export a Config instance named 'config'")
    validate_config(module.config)
    return module.config


def validate_config(cfg: Config) -> None:
    if cfg.use_se:
        raise ValueError("SE blocks are not part of the released UAA checkpoints")
    if cfg.num_epochs <= 0:
        raise ValueError("num_epochs must be positive")
    if cfg.batch_size <= 0 or cfg.workers < 0 or cfg.image_size <= 0:
        raise ValueError("Invalid batch size, worker count, or image size")
    aug = cfg.augmentation
    for name in ("g_ratio", "t_ratio"):
        value = getattr(aug, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")
    if aug.g_k < 1 or aug.t_k < 1:
        raise ValueError("g_k and t_k must be >= 1")
    if not aug.serial and aug.geometric and aug.textural and aug.g_ratio + aug.t_ratio > 1.0:
        raise ValueError("Parallel augmentation requires g_ratio + t_ratio <= 1")


def with_overrides(cfg: Config, **overrides: Any) -> Config:
    for key, value in overrides.items():
        if value is None:
            continue
        if not hasattr(cfg, key):
            raise AttributeError(f"Unknown config field: {key}")
        setattr(cfg, key, value)
    validate_config(cfg)
    return cfg
