from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .momentum import MomentumTracker


class TexturalAugmentation(nn.Module):
    def __init__(
        self,
        generator: nn.Module,
        identity_encoder: nn.Module,
        *,
        latent_dim: int = 16,
        generator_size: int = 128,
        alpha: float = 0.1,
        epsilon: float = 0.314,
        iterations: int = 2,
        momentum_ratio: Optional[float] = 0.25,
        record: bool = False,
        record_freq: int = 1,
    ):
        super().__init__()
        self.generator = generator
        self.identity_encoder = identity_encoder
        self.latent_dim = latent_dim
        self.generator_size = generator_size
        self.alpha = alpha
        self.epsilon = epsilon
        self.iterations = iterations
        self.momentum = MomentumTracker(momentum_ratio) if momentum_ratio is not None else None
        self.record = record
        self.record_freq = record_freq
        self.calls = 0
        self.records: Dict[str, List[torch.Tensor]] = {"o": []}
        self.criterion = nn.CrossEntropyLoss()

    def _generate(self, images: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            identity_features = self.identity_encoder.extract_feats(images)
        return self.generator(identity_features, [latent])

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
        target_size = images.shape[-2:]
        device, dtype = images.device, images.dtype
        sampled_values = np.random.normal(
            0.0, 1.0, (batch_size, self.latent_dim)
        ).astype(np.float32)
        sampled_latent = torch.from_numpy(sampled_values).to(device=device, dtype=dtype)
        if self.momentum is not None:
            sampled_latent = self.momentum.blend(sampled_latent)
        eta_alpha = float(np.random.normal(self.alpha, 0.001))
        latent = sampled_latent.detach().clone()
        generator_input = F.interpolate(
            images, size=(self.generator_size, self.generator_size)
        )

        for _ in range(self.iterations):
            latent.requires_grad_()
            candidate = self._generate(generator_input, latent)
            candidate = F.interpolate(candidate, size=target_size)
            with torch.enable_grad():
                embeddings = backbone(candidate)
                logits = classifier(embeddings, labels)
                loss = self.criterion(logits, labels)
                grad = torch.autograd.grad(loss, [latent])[0]
            latent = latent.detach() + eta_alpha * torch.sign(grad.detach())
            latent = torch.minimum(
                torch.maximum(latent, sampled_latent - self.epsilon),
                sampled_latent + self.epsilon,
            )

        if self.momentum is not None:
            self.momentum.update(latent)
        if self.record and self.calls % self.record_freq == 0:
            self.records["o"].append(latent.detach().cpu())
        with torch.no_grad():
            generated = self._generate(generator_input, latent)
            return F.interpolate(generated, size=target_size)
