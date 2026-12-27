import pytest
import torch
from torch.nn import functional as F

from models.losses import ArcFace


@pytest.mark.parametrize("scale,margin", [(64.0, 0.5), (16.0, 0.0), (32.0, 0.25)])
def test_arcface_scores_and_gradients(scale, margin):
    torch.manual_seed(17)
    head = ArcFace(24, 7, s=scale, m=margin).double()
    x = torch.randn(6, 24, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0, 6, 2, -1, 2, 5])

    cosine = F.cosine_similarity(x[:, None, :], head.kernel.T[None, :, :], dim=2)
    target_mask = labels[:, None] == torch.arange(7)
    angles = cosine.acos() + target_mask.double() * margin
    expected = scale * angles.cos()
    actual = head(x, labels)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)

    upstream = torch.randn_like(expected)
    grads = torch.autograd.grad(actual, (x, head.kernel), upstream)
    reference = torch.autograd.grad(expected, (x, head.kernel), upstream)
    for grad, ref in zip(grads, reference):
        torch.testing.assert_close(grad, ref, rtol=1e-10, atol=1e-10)


def test_arcface_checkpoint_and_aligned_vectors():
    head = ArcFace(2, 3)
    head.load_state_dict({"kernel": torch.tensor([[1., -1., 0.], [0., 0., 1.]])}, strict=True)
    x = torch.tensor([[1., 0.], [1., 0.], [1., 0.]], requires_grad=True)
    scores = head(x, torch.tensor([0, 1, -1]))
    c = torch.tensor(head.m).cos().item()
    expected = head.s * torch.tensor([[c, -1., 0.], [1., -c, 0.], [1., -1., 0.]])
    torch.testing.assert_close(scores, expected)
    scores.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(head.kernel.grad).all()


def test_arcface_rejects_missing_labels():
    with pytest.raises(ValueError, match="one label"):
        ArcFace(4, 3)(torch.randn(2, 4), torch.tensor([1]))
