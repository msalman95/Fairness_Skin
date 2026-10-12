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


# ---------------- Sub-center ArcFace (k > 1) ----------------

@pytest.mark.parametrize("k", [2, 3, 5])
def test_subcenter_shapes(k):
    net = make(k=k).train()
    x, y = torch.randn(4, 3, 112, 112), torch.randint(0, NUM_CLASSES, (4,))
    assert net.arcface.kernel.shape == (EMB, NUM_CLASSES * k)
    assert net(x, y).shape == (4, NUM_CLASSES) and net(x).shape == (4, NUM_CLASSES)
    assert net.arcface.subcenter_cosine(net.eval().embed(x)).shape == (4, NUM_CLASSES, k)


def test_subcenter_class_cosine_is_max_over_its_subcenters():
    """Columns c*k ... c*k + k-1 belong to class c; the class cosine is their max."""
    torch.manual_seed(0)
    k = 3
    head = ArcFace(EMB, NUM_CLASSES, s=4.0, m=0.1, k=k)
    emb = F.normalize(torch.randn(16, EMB), dim=1)
    full = (emb @ F.normalize(head.kernel, dim=0)).clamp(-1 + head.eps, 1 - head.eps)
    for c in range(NUM_CLASSES):
        assert torch.allclose(head.cosine(emb)[:, c], full[:, c * k:(c + 1) * k].max(dim=1).values)


def test_subcenter_margin_on_true_class_max():
    torch.manual_seed(0)
    head = ArcFace(EMB, NUM_CLASSES, s=4.0, m=0.1, k=3)
    emb = F.normalize(torch.randn(16, EMB), dim=1)
    y = torch.randint(0, NUM_CLASSES, (16,))
    cos, marg = head.cosine(emb), head(emb, y)
    true = F.one_hot(y, NUM_CLASSES).bool()
    assert torch.allclose(marg[true], 4.0 * torch.cos(cos[true].acos() + 0.1), atol=1e-6)
    assert torch.allclose(marg[~true], 4.0 * cos[~true], atol=1e-6)


def test_subcenter_gradient_only_to_winning_subcenter():
    """Max pooling: of the k sub-centers of a class, only the one that wins gets a gradient."""
    torch.manual_seed(0)
    k = 3
    head = ArcFace(EMB, 2, s=4.0, m=0.1, k=k)
    emb = F.normalize(torch.randn(1, EMB), dim=1)
    win = head.subcenter_cosine(emb)[0, 0].argmax().item()
    F.cross_entropy(head(emb, torch.tensor([0])), torch.tensor([0])).backward()
    g = head.kernel.grad[:, :k].abs().sum(dim=0)
    assert g[win] > 0 and all(g[j] == 0 for j in range(k) if j != win)


def test_k1_is_unchanged_arcface():
    """k = 1 gives the same kernel shape and keys as before, so old checkpoints load."""
    assert make(k=1).arcface.kernel.shape == (EMB, NUM_CLASSES)
    assert make(k=1).state_dict().keys() == make().state_dict().keys()
