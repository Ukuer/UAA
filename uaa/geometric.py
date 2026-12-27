from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .momentum import MomentumTracker


def pad_with_value(img: torch.Tensor, pad_size: int = 1, pad_value: float = -1.0) -> torch.Tensor:
    return F.pad(img, (pad_size, pad_size, pad_size, pad_size), "constant", pad_value)


class GeometricAugmentation(nn.Module):
    def __init__(
        self,
        *,
        eta_scale: float = 0.1,
        eta_theta: float = 0.1,
        eta_t: float = 0.1,
        iterations: int = 1,
        momentum_ratio: Optional[float] = 0.5,
        source_translation_clamp: bool = True,
        record: bool = False,
        record_freq: int = 1,
    ):
        super().__init__()
        self.eta_scale = eta_scale
        self.eta_theta = eta_theta
        self.eta_t = eta_t
        self.iterations = iterations
        self.scale_momentum = (
            MomentumTracker(momentum_ratio) if momentum_ratio is not None else None
        )
        self.theta_momentum = (
            MomentumTracker(momentum_ratio) if momentum_ratio is not None else None
        )
        self.translation_momentum = (
            MomentumTracker(momentum_ratio) if momentum_ratio is not None else None
        )
        self.source_translation_clamp = source_translation_clamp
        self.record = record
        self.record_freq = record_freq
        self.calls = 0
        self.records: Dict[str, List[torch.Tensor]] = {"scale": [], "theta": [], "t": []}
        self.criterion = nn.CrossEntropyLoss()

    @staticmethod
    def _matrix(scale: torch.Tensor, theta: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        rotation = torch.stack(
            [
                scale * cos_theta,
                -scale * sin_theta,
                scale * sin_theta,
                scale * cos_theta,
            ],
            dim=-1,
        ).view(-1, 2, 2)
        return torch.cat([rotation, t.view(-1, 2, 1)], dim=-1)

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        *,
        backbone: nn.Module,
        classifier: nn.Module,
    ) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected NCHW images, got shape {tuple(images.shape)}")
        self.calls += 1
        batch_size = images.shape[0]
        device, dtype = images.device, images.dtype

        eta_scale = float(np.random.normal(self.eta_scale, 0.001))
        eta_theta = float(np.random.normal(self.eta_theta, 0.001))
        eta_t = float(np.random.normal(self.eta_t, 0.001))
        def normal(mean, std, shape):
            values = np.random.normal(mean, std, shape).astype(np.float32)
            return torch.from_numpy(values).to(device=device, dtype=dtype)

        sampled_scale = normal(1.0, 0.01, (batch_size, 1))
        sampled_theta = normal(0.0, 0.01, (batch_size, 1))
        sampled_t = normal(0.0, 0.01, (batch_size, 2))

        if self.scale_momentum is not None:
            sampled_scale = self.scale_momentum.blend(sampled_scale, mean=1.0)
            sampled_theta = self.theta_momentum.blend(sampled_theta)
            sampled_t = self.translation_momentum.blend(sampled_t)

        scale = sampled_scale.detach().clone()
        theta = sampled_theta.detach().clone()
        translation = sampled_t.detach().clone()
        padded = pad_with_value(images)

        for _ in range(self.iterations):
            scale.requires_grad_()
            theta.requires_grad_()
            translation.requires_grad_()
            grid = F.affine_grid(
                self._matrix(scale, theta, translation), images.size(), align_corners=False
            )
            candidate = F.grid_sample(
                padded, grid, padding_mode="border", align_corners=False
            )
            with torch.enable_grad():
                embeddings = backbone(candidate)
                logits = classifier(embeddings, labels)
                loss = self.criterion(logits, labels)
                grad_scale, grad_theta, grad_t = torch.autograd.grad(
                    loss, [scale, theta, translation]
                )
            scale = scale.detach() + eta_scale * torch.sign(grad_scale.detach())
            theta = theta.detach() + eta_theta * torch.sign(grad_theta.detach())
            translation = translation.detach() + eta_t * torch.sign(grad_t.detach())
            scale = torch.minimum(
                torch.maximum(scale, sampled_scale - 0.5), sampled_scale + 1.5
            )
            theta = torch.minimum(
                torch.maximum(theta, sampled_theta - 0.8), sampled_theta + 0.8
            )
            translation_upper = (
                sampled_theta + 0.3
                if self.source_translation_clamp
                else sampled_t + 0.3
            )
            translation = torch.minimum(
                torch.maximum(translation, sampled_t - 0.3), translation_upper
            )

        if self.scale_momentum is not None:
            self.scale_momentum.update(scale)
            self.theta_momentum.update(theta)
            self.translation_momentum.update(translation)
        if self.record and self.calls % self.record_freq == 0:
            self.records["scale"].append(scale.detach().cpu())
            self.records["theta"].append(theta.detach().cpu())
            self.records["t"].append(translation.detach().cpu())

        with torch.no_grad():
            grid = F.affine_grid(
                self._matrix(scale, theta, translation), images.size(), align_corners=False
            )
            return F.grid_sample(
                padded, grid, padding_mode="border", align_corners=False
            )
