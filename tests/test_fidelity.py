import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

from tests.test_augmentation import (
    DummyGenerator,
    DummyIdentity,
    TinyBackbone,
    TinyClassifier,
)
from uaa.geometric import GeometricAugmentation, pad_with_value
from uaa.textural import TexturalAugmentation


def reference_geometric(img, labels, backbone, classifier, k=2):
    criterion = nn.CrossEntropyLoss()
    batch_size = img.shape[0]
    eta_scale = np.random.normal(0.1, 0.001)
    eta_theta = np.random.normal(0.1, 0.001)
    eta_t = np.random.normal(0.1, 0.001)
    sampled_scale = torch.FloatTensor(np.random.normal(1, 0.01, (batch_size, 1)))
    sampled_theta = torch.FloatTensor(np.random.normal(0, 0.01, (batch_size, 1)))
    sampled_t = torch.FloatTensor(np.random.normal(0, 0.01, (batch_size, 2)))
    sampled_scale, sampled_theta, sampled_t = (
        Variable(sampled_scale),
        Variable(sampled_theta),
        Variable(sampled_t),
    )
    scale, theta, translation = sampled_scale.detach(), sampled_theta.detach(), sampled_t.detach()
    for _ in range(k):
        scale.requires_grad_()
        theta.requires_grad_()
        translation.requires_grad_()
        cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
        rotation = torch.stack(
            [
                torch.mul(scale, cos_theta),
                torch.mul(-scale, sin_theta),
                torch.mul(scale, sin_theta),
                torch.mul(scale, cos_theta),
            ],
            dim=-1,
        ).view(batch_size, 2, 2)
        matrix = torch.cat([rotation, translation.view(batch_size, 2, 1)], dim=-1)
        grid = F.affine_grid(matrix, img.size(), align_corners=False)
        updated = F.grid_sample(pad_with_value(img), grid, padding_mode="border", align_corners=False)
        with torch.enable_grad():
            embeddings = backbone(updated)
            logits = classifier(embeddings, labels)
            loss = criterion(logits, labels)
            grad_scale, grad_theta, grad_t = torch.autograd.grad(
                loss, [scale, theta, translation]
            )
        scale = scale.detach() + eta_scale * torch.sign(grad_scale.detach())
        theta = theta.detach() + eta_theta * torch.sign(grad_theta.detach())
        translation = translation.detach() + eta_t * torch.sign(grad_t.detach())
        scale = torch.min(torch.max(scale, sampled_scale - 0.5), sampled_scale + 1.5)
        theta = torch.min(torch.max(theta, sampled_theta - 0.8), sampled_theta + 0.8)
        translation = torch.min(
            torch.max(translation, sampled_t - 0.3), sampled_theta + 0.3
        )
    cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
    rotation = torch.stack(
        [
            scale * cos_theta,
            -scale * sin_theta,
            scale * sin_theta,
            scale * cos_theta,
        ],
        dim=-1,
    ).view(batch_size, 2, 2)
    matrix = torch.cat([rotation, translation.view(batch_size, 2, 1)], dim=-1)
    grid = F.affine_grid(matrix, img.size(), align_corners=False)
    return F.grid_sample(pad_with_value(img), grid, padding_mode="border", align_corners=False)


def reference_texture(images, labels, backbone, classifier, generator, identity, k=2):
    criterion = nn.CrossEntropyLoss()
    batch_size = images.shape[0]
    values = torch.FloatTensor(np.random.normal(0, 1, (batch_size, 16)))
    sampled_latent = Variable(values)
    eta_alpha = np.random.normal(0.1, 0.001)
    latent = sampled_latent.detach()
    images = F.interpolate(images, size=(128, 128))

    def generate(source, code):
        with torch.no_grad():
            feats = identity.extract_feats(source)
        return generator(feats, [code])

    for _ in range(k):
        latent.requires_grad_()
        updated = F.interpolate(generate(images, latent), size=(112, 112))
        with torch.enable_grad():
            embeddings = backbone(updated)
            logits = classifier(embeddings, labels)
            loss = criterion(logits, labels)
            grad = torch.autograd.grad(loss, [latent])[0]
        latent = latent.detach() + eta_alpha * torch.sign(grad.detach())
        latent = torch.min(torch.max(latent, sampled_latent - 0.314), sampled_latent + 0.314)
    return F.interpolate(generate(images, latent), size=(112, 112))


def test_geometric_matches_research_formula():
    torch.manual_seed(2)
    backbone, classifier = TinyBackbone(), TinyClassifier()
    backbone.eval().requires_grad_(False)
    classifier.eval().requires_grad_(False)
    images = torch.randn(4, 3, 16, 16)
    labels = torch.tensor([0, 1, 2, 1])
    np.random.seed(7)
    expected = reference_geometric(images, labels, backbone, classifier)
    np.random.seed(7)
    actual = GeometricAugmentation(iterations=2, momentum_ratio=None)(
        images, labels, backbone=backbone, classifier=classifier
    )
    torch.testing.assert_close(actual, expected)


def test_textural_matches_research_formula():
    torch.manual_seed(2)
    backbone, classifier = TinyBackbone(), TinyClassifier()
    generator, identity = DummyGenerator(), DummyIdentity()
    for module in (backbone, classifier, generator):
        module.eval().requires_grad_(False)
    images = torch.randn(3, 3, 112, 112)
    labels = torch.tensor([0, 1, 2])
    np.random.seed(9)
    expected = reference_texture(
        images, labels, backbone, classifier, generator, identity
    )
    np.random.seed(9)
    actual = TexturalAugmentation(
        generator, identity, iterations=2, momentum_ratio=None
    )(images, labels, backbone=backbone, classifier=classifier)
    torch.testing.assert_close(actual, expected)
