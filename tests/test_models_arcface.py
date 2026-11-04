"""Tests for the ArcFace model in scripts/models.py.
Run: python -m pytest tests/test_models_arcface.py
"""
import math

import pytest
import torch
import torch.nn.functional as F

from scripts.models import ArcFace, build_arcface

NUM_CLASSES, EMB = 8, 128


def make(arch="resnet18", **kw):
    torch.manual_seed(0)
    return build_arcface(arch, NUM_CLASSES, embedding_dim=EMB, pretrained=False, **kw)


@pytest.mark.parametrize("arch", ["resnet18", "vgg11_bn"])
def test_shapes(arch):
    net = make(arch).train()
    x, y = torch.randn(4, 3, 112, 112), torch.randint(0, NUM_CLASSES, (4,))
    assert net(x, y).shape == (4, NUM_CLASSES)
    assert net(x).shape == (4, NUM_CLASSES)            # train mode, no labels: plain logits
    emb = net.eval().embed(x)
    assert emb.shape == (4, EMB)
    assert torch.allclose(emb.norm(dim=1), torch.ones(4), atol=1e-5)


def test_unknown_arch():
    with pytest.raises(ValueError):
        make("vgg11")


def test_margin_only_on_true_class():
    torch.manual_seed(0)
    head = ArcFace(EMB, NUM_CLASSES, s=4.0, m=0.1)
    emb = F.normalize(torch.randn(16, EMB), dim=1)
    y = torch.randint(0, NUM_CLASSES, (16,))
    plain, marg = head(emb), head(emb, y)
    cos = head.cosine(emb)
    assert torch.allclose(plain, 4.0 * cos)
    true = F.one_hot(y, NUM_CLASSES).bool()
    assert torch.allclose(marg[~true], plain[~true], atol=1e-6)   # cos(acos(x)) round-off
    expected = 4.0 * torch.cos(cos[true].acos() + 0.1)
    assert torch.allclose(marg[true], expected, atol=1e-6)
    assert (marg[true] < plain[true]).all()
    assert plain.abs().max() <= 4.0


def test_theta_clipped_at_pi():
    """theta + m > pi must not wrap around (cos would go up again)."""
    head = ArcFace(2, 2, s=1.0, m=0.5)
    with torch.no_grad():
        head.kernel.copy_(torch.eye(2))
    emb = torch.tensor([[-1.0, 0.0]])                  # theta ~ pi for class 0
    out = head(emb, torch.tensor([0]))
    assert torch.isclose(out[0, 0], torch.tensor(math.cos(math.pi - head.eps)), atol=1e-6)


def test_eval_uses_no_margin():
    net = make().eval()
    x = torch.randn(4, 3, 112, 112)
    assert torch.allclose(net(x), net.arcface.s * net.arcface.cosine(net.embed(x)))


def test_gradients_reach_kernel_and_backbone():
    net = make().train()
    x, y = torch.randn(4, 3, 112, 112), torch.randint(0, NUM_CLASSES, (4,))
    F.cross_entropy(net(x, y), y).backward()
    assert net.arcface.kernel.grad.abs().sum() > 0
    assert net.backbone.conv1.weight.grad.abs().sum() > 0


def test_old_checkpoint_keys():
    """Same key names as our old ArcFaceModel (commit b7151d1), so old weights load."""
    keys = set(make().state_dict())
    assert "arcface.kernel" in keys
    assert "backbone.fc.layers.1.weight" in keys
    assert all(k.startswith(("backbone.", "arcface.")) for k in keys)


def test_dropout_setting():
    assert make(dropout=0.2).backbone.fc.layers[0].p == 0.2
