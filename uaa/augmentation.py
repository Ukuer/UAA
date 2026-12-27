from dataclasses import replace
from typing import Dict, Optional

import torch
import torch.nn as nn

from configs.default import AugmentationConfig, Config
from models.backbones import get_identity_encoder
from models.generator import PalmGenerator
from utils.checkpoint import load_module_weights

from .geometric import GeometricAugmentation
from .textural import TexturalAugmentation


class UAA(nn.Module):
    def __init__(
        self,
        *,
        geometric: Optional[bool] = None,
        textural: Optional[bool] = None,
        momentum: Optional[bool] = None,
        generator_path: Optional[str] = None,
        identity_path: Optional[str] = None,
        generator: Optional[nn.Module] = None,
        identity_encoder: Optional[nn.Module] = None,
        config: Optional[AugmentationConfig] = None,
        **overrides,
    ):
        super().__init__()
        settings = replace(config) if config is not None else AugmentationConfig()
        values = {
            "geometric": geometric,
            "textural": textural,
            "momentum": momentum,
        }
        for key, value in overrides.items():
            if not hasattr(settings, key):
                raise AttributeError(f"Unknown UAA option: {key}")
            values[key] = value
        for key, value in values.items():
            if value is not None:
                setattr(settings, key, value)
        if generator_path is not None:
            settings.generator_path = generator_path
        if identity_path is not None:
            settings.identity_path = identity_path
        self.settings = settings
        self.geometric_module: Optional[GeometricAugmentation] = None
        self.textural_module: Optional[TexturalAugmentation] = None

        if settings.geometric:
            self.geometric_module = GeometricAugmentation(
                eta_scale=settings.g_eta_scale,
                eta_theta=settings.g_eta_theta,
                eta_t=settings.g_eta_t,
                iterations=settings.g_k,
                momentum_ratio=settings.g_ema_ratio if settings.momentum else None,
                source_translation_clamp=settings.g_source_translation_clamp,
                record=settings.record,
                record_freq=settings.record_freq,
            )
        if settings.textural:
            if generator is None:
                generator = PalmGenerator(size=settings.generator_size)
                load_module_weights(generator, settings.generator_path)
            if identity_encoder is None:
                identity_encoder = get_identity_encoder(num_features=512)
                load_module_weights(identity_encoder, settings.identity_path)
            self._freeze(generator)
            self._freeze(identity_encoder)
            self.textural_module = TexturalAugmentation(
                generator,
                identity_encoder,
                latent_dim=settings.latent_dim,
                generator_size=settings.generator_size,
                alpha=settings.t_alpha,
                epsilon=settings.t_epsilon,
                iterations=settings.t_k,
                momentum_ratio=settings.t_ema_ratio if settings.momentum else None,
                record=settings.record,
                record_freq=settings.record_freq,
            )

    @staticmethod
    def _freeze(module: nn.Module) -> None:
        module.eval()
        module.requires_grad_(False)

    @classmethod
    def from_config(cls, cfg: Config, device: Optional[torch.device] = None) -> "UAA":
        augmentor = cls(config=cfg.augmentation)
        return augmentor.to(device) if device is not None else augmentor

    @property
    def generator(self):
        return self.textural_module.generator if self.textural_module is not None else None

    @property
    def identity_encoder(self):
        return self.textural_module.identity_encoder if self.textural_module is not None else None

    @property
    def record_list(self) -> Dict[str, list]:
        records = {}
        if self.geometric_module is not None:
            records.update(self.geometric_module.records)
        if self.textural_module is not None:
            records.update(self.textural_module.records)
        return records

    def _ensure_device(self, images: torch.Tensor) -> None:
        modules = [m for m in (self.geometric_module, self.textural_module) if m is not None]
        for module in modules:
            parameter = next(module.parameters(), None)
            if parameter is not None and parameter.device != images.device:
                self.to(images.device)
                return

    def apply_geometric(self, images, labels, *, backbone, classifier):
        self._ensure_device(images)
        if self.geometric_module is None:
            raise RuntimeError("Geometric augmentation is disabled in this UAA instance")
        return self.geometric_module(images, labels, backbone=backbone, classifier=classifier)

    def apply_textural(self, images, labels, *, backbone, classifier):
        self._ensure_device(images)
        if self.textural_module is None:
            raise RuntimeError("Textural augmentation is disabled in this UAA instance")
        return self.textural_module(images, labels, backbone=backbone, classifier=classifier)

    def _serial(self, images, labels, *, backbone, classifier):
        settings = self.settings
        batch_size = images.shape[0]
        selected_indices = None
        if self.geometric_module is not None:
            batch_g = int(batch_size * settings.g_ratio)
            selected_indices = torch.randperm(batch_size, device=images.device)
            idx_g, idx_o = selected_indices[:batch_g], selected_indices[batch_g:]
            geo = self.geometric_module(
                images[idx_g], labels[idx_g], backbone=backbone, classifier=classifier
            )
            images = torch.cat((geo, images[idx_o]), dim=0)
            labels = torch.cat((labels[idx_g], labels[idx_o]), dim=0)
        if self.textural_module is not None:
            batch_t = int(batch_size * settings.t_ratio)
            if not settings.serial_same or selected_indices is None:
                selected_indices = torch.randperm(batch_size, device=images.device)
            idx_t, idx_o = selected_indices[:batch_t], selected_indices[batch_t:]
            texture = self.textural_module(
                images[idx_t], labels[idx_t], backbone=backbone, classifier=classifier
            )
            images = torch.cat((texture, images[idx_o]), dim=0)
            labels = torch.cat((labels[idx_t], labels[idx_o]), dim=0)
        return images, labels

    def _parallel(self, images, labels, *, backbone, classifier):
        settings = self.settings
        batch_size = images.shape[0]
        g_ratio = settings.g_ratio if self.geometric_module is not None else 0.0
        t_ratio = settings.t_ratio if self.textural_module is not None else 0.0
        if g_ratio + t_ratio > 1.0:
            raise ValueError("Parallel augmentation requires g_ratio + t_ratio <= 1")
        batch_g, batch_t = int(batch_size * g_ratio), int(batch_size * t_ratio)
        perm = torch.randperm(batch_size, device=images.device)
        idx_g = perm[:batch_g]
        idx_t = perm[batch_g : batch_g + batch_t]
        idx_o = perm[batch_g + batch_t :]
        geo = (
            self.geometric_module(images[idx_g], labels[idx_g], backbone=backbone, classifier=classifier)
            if self.geometric_module is not None
            else images[idx_g]
        )
        texture = (
            self.textural_module(images[idx_t], labels[idx_t], backbone=backbone, classifier=classifier)
            if self.textural_module is not None
            else images[idx_t]
        )
        return (
            torch.cat((geo, texture, images[idx_o]), dim=0),
            torch.cat((labels[idx_g], labels[idx_t], labels[idx_o]), dim=0),
        )

    def forward(self, images, labels, *, backbone: nn.Module, classifier: nn.Module):
        self._ensure_device(images)
        if not self.settings.enabled:
            return images, labels
        if self.settings.serial:
            return self._serial(images, labels, backbone=backbone, classifier=classifier)
        return self._parallel(images, labels, backbone=backbone, classifier=classifier)

    def save(self, path: str) -> None:
        torch.save(self.record_list, path)
