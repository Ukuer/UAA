from pathlib import Path

import pytest
import torch
from torch import nn

from configs.default import AugmentationConfig
from uaa import UAA
from utils.config import load_config


class StubAugmenter(nn.Module):
    def __init__(self, delta, channels):
        super().__init__()
        self.delta = delta
        self.channels = channels

    def forward(self, images, labels, *, backbone, classifier):
        return images + self.delta


class DummyIdentity(nn.Module):
    def extract_feats(self, images):
        raise AssertionError("stub test should not call generator")


class DummyGenerator(nn.Module):
    def forward(self, features, styles):
        raise AssertionError("stub test should not call generator")


def test_serial_pipeline_preserves_batch_and_label_pairing():
    torch.manual_seed(0)
    api = UAA(generator=DummyGenerator(), identity_encoder=DummyIdentity(), momentum=False)
    api.geometric_module = StubAugmenter(2.0, 3)
    api.textural_module = StubAugmenter(5.0, 3)
    labels = torch.arange(8)
    images = labels.float().view(8, 1, 1, 1).expand(8, 3, 8, 8).clone()
    out_images, out_labels = api(
        images, labels, backbone=nn.Identity(), classifier=nn.Identity()
    )
    assert out_images.shape == images.shape
    assert torch.equal(torch.sort(out_labels).values, labels)
    for image, label in zip(out_images, out_labels):
        delta = float(image.flatten()[0]) - float(label)
        assert delta in {0.0, 2.0, 5.0, 7.0}


def test_baseline_is_identity():
    api = UAA(geometric=False, textural=False, momentum=False)
    images = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([3, 4])
    out_images, out_labels = api(
        images, labels, backbone=nn.Identity(), classifier=nn.Identity()
    )
    assert out_images is images
    assert out_labels is labels


@pytest.mark.parametrize(
    "path", ["configs/baseline.py", "configs/uaa.py", "configs/ablation/geometry.py"]
)
def test_configs_load(path):
    cfg = load_config(str(Path(__file__).resolve().parents[1] / path))
    assert cfg.experiment


def test_paper_defaults_and_ablation_switches():
    cfg = load_config("configs/uaa.py")
    assert cfg == load_config("configs/uaa_s.py")
    assert cfg.num_epochs == 30 and cfg.augmentation.serial
    assert cfg.augmentation.t_ema_ratio == 0.25
    geometry = UAA.from_config(load_config("configs/ablation/geometry.py"))
    assert geometry.textural_module is None
    assert geometry.geometric_module.scale_momentum is None
    texture = UAA(config=load_config("configs/ablation/texture.py").augmentation,
                  generator=DummyGenerator(), identity_encoder=DummyIdentity())
    assert texture.geometric_module is None
    assert texture.textural_module.momentum is None


def test_parallel_halves_are_disjoint():
    cfg = load_config("configs/uaa_p.py")
    api = UAA(config=cfg.augmentation, generator=DummyGenerator(), identity_encoder=DummyIdentity())
    api.geometric_module = StubAugmenter(2, 3)
    api.textural_module = StubAugmenter(5, 3)
    labels = torch.arange(8)
    images = labels.float().view(8, 1, 1, 1)
    out, ids = api(images, labels, backbone=nn.Identity(), classifier=nn.Identity())
    assert sorted(ids.tolist()) == labels.tolist()
    assert sorted((out.flatten() - ids).tolist()) == [2] * 4 + [5] * 4
    cfg.augmentation.g_ratio = 0.6
    from utils.config import validate_config
    with pytest.raises(ValueError, match="Parallel"):
        validate_config(cfg)


def test_demo_prediction_has_no_class_zero_penalty():
    from demo import predict_label
    from models.losses import ArcFace
    head = ArcFace(2, 2)
    with torch.no_grad():
        head.kernel.copy_(torch.tensor([[0.9, 0.8], [0.43589, 0.6]]))
    assert predict_label(nn.Identity(), head, torch.eye(2)).tolist() == [0, 1]
