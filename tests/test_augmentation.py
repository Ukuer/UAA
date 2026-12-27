from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from uaa.geometric import GeometricAugmentation
from uaa.textural import TexturalAugmentation
from models.generator.ops import fused_leaky_relu


class TinyBackbone(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4, 3, padding=1)

    def forward(self, images):
        pooled = F.adaptive_avg_pool2d(torch.tanh(self.conv(images)), 1)
        return pooled.flatten(1)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 3)

    def forward(self, embeddings, labels):
        return self.linear(embeddings)


class DummyIdentity(nn.Module):
    def extract_feats(self, images):
        reduced = F.adaptive_avg_pool2d(images, 8)
        return [reduced, reduced, reduced, reduced]


class DummyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_rgb = nn.Linear(16, 3)

    def forward(self, identity_features, styles):
        color = torch.tanh(self.to_rgb(styles[0])).view(-1, 3, 1, 1)
        return identity_features[0] * 0.1 + color


def test_geometric_runs_without_backbone_parameter_gradients_and_tracks_momentum():
    torch.manual_seed(0)
    backbone = TinyBackbone()
    classifier = TinyClassifier()
    backbone.requires_grad_(False)
    classifier.requires_grad_(False)
    module = GeometricAugmentation(
        iterations=2, momentum_ratio=0.5, record=True, record_freq=1
    )
    images = torch.randn(4, 3, 16, 16)
    labels = torch.tensor([0, 1, 2, 1])
    output = module(images, labels, backbone=backbone, classifier=classifier)
    assert output.shape == images.shape
    assert torch.isfinite(output).all()
    assert not output.requires_grad
    assert module.scale_momentum.value.shape == (4, 1)
    assert module.theta_momentum.value.shape == (4, 1)
    assert module.translation_momentum.value.shape == (4, 2)
    assert len(module.records["scale"]) == 1
    assert module.records["scale"][0].shape == (4, 1)
    module(images, labels, backbone=backbone, classifier=classifier)
    assert len(module.records["theta"]) == 2


def test_textural_updates_latent_and_records_it():
    torch.manual_seed(0)
    backbone = TinyBackbone()
    classifier = TinyClassifier()
    backbone.requires_grad_(False)
    classifier.requires_grad_(False)
    generator = DummyGenerator()
    generator.requires_grad_(False)
    module = TexturalAugmentation(
        generator,
        DummyIdentity(),
        iterations=2,
        momentum_ratio=0.2,
        record=True,
    )
    images = torch.randn(3, 3, 16, 16)
    labels = torch.tensor([0, 1, 2])
    output = module(images, labels, backbone=backbone, classifier=classifier)
    assert output.shape == images.shape
    assert torch.isfinite(output).all()
    assert not output.requires_grad
    assert module.momentum.value is not None
    assert module.momentum.value.shape == (3, 16)
    assert module.records["o"][0].shape == (3, 16)


def test_momentum_shifts_mean_without_shrinking_noise():
    from uaa.momentum import MomentumTracker
    tracker = MomentumTracker(0.5)
    draws = torch.tensor([0.9, 1.1])
    torch.testing.assert_close(tracker.blend(draws, mean=1), draws)
    tracker.update(torch.tensor([1.2, 1.2]))
    torch.testing.assert_close(tracker.blend(draws, mean=1), torch.tensor([1.0, 1.2]))


def test_fused_leaky_relu_preserves_linear_channel_shape():
    values = torch.tensor([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
    bias = torch.tensor([0.1, -0.2, 0.3])
    expected = F.leaky_relu(values + bias, negative_slope=0.2) * 2 ** 0.5
    actual = fused_leaky_relu(values, bias)
    assert actual.shape == values.shape
    torch.testing.assert_close(actual, expected)
