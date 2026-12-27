from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AugmentationConfig:
    geometric: bool = True
    textural: bool = True
    momentum: bool = True

    g_eta_scale: float = 0.1
    g_eta_theta: float = 0.1
    g_eta_t: float = 0.1
    g_ratio: float = 0.5
    g_k: int = 1
    g_ema_ratio: float = 0.5
    # True anchors the upper translation bound to rotation instead of translation.

    g_source_translation_clamp: bool = True

    t_epsilon: float = 0.314
    t_alpha: float = 0.1
    t_ratio: float = 0.5
    t_k: int = 2
    t_ema_ratio: float = 0.25
    latent_dim: int = 16
    generator_size: int = 128

    serial: bool = True
    serial_same: bool = False
    record: bool = False
    record_freq: int = 1

    generator_path: str = "weights/generator.pth"
    identity_path: str = "weights/identity_encoder.pth"

    @property
    def enabled(self) -> bool:
        return self.geometric or self.textural


@dataclass
class Config:
    experiment: str = "uaa"
    output: str = "runs/uaa"
    data_root: str = "datasets/recognition-std/train"
    num_classes: Optional[int] = None

    backbone: str = "ir50"
    embedding_size: int = 512
    use_se: bool = False
    image_size: int = 112
    num_epochs: int = 30

    batch_size: int = 64
    workers: int = 8
    lr: float = 0.1
    reference_batch_size: int = 512
    lr_multiplier: float = 2.0
    optimizer_momentum: float = 0.9
    weight_decay: float = 5e-4
    gradient_clip: float = 5.0

    arcface_scale: float = 64.0
    arcface_margin: float = 0.5

    save_every: int = 2
    log_every: int = 10
    seed: int = 0
    augmentation_start_epoch: int = 1
    resume: str = ""
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)


def make_config(
    *, experiment: str, output: str, augmentation: Optional[AugmentationConfig] = None
) -> Config:
    cfg = Config(experiment=experiment, output=output)
    cfg.augmentation = augmentation if augmentation is not None else AugmentationConfig()
    return cfg
