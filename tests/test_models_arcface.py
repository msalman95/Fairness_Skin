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


# ---------------- Sub-center ArcFace (Deng et al., ECCV 2020) ----------------

def test_subcenters_1_is_plain_arcface():
    """K = 1: same kernel shape and init as before, so old checkpoints and runs are unchanged."""
    torch.manual_seed(0)
    old = ArcFace(EMB, NUM_CLASSES, s=4.0, m=0.1)
    torch.manual_seed(0)
    new = ArcFace(EMB, NUM_CLASSES, s=4.0, m=0.1, subcenters=1)
    assert new.kernel.shape == (EMB, NUM_CLASSES)
    assert torch.equal(old.kernel, new.kernel)
    emb = F.normalize(torch.randn(8, EMB), dim=1)
    y = torch.randint(0, NUM_CLASSES, (8,))
    assert torch.equal(old(emb, y), new(emb, y))
    assert torch.equal(old(emb), new(emb))


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("arch", ["resnet18", "vgg11_bn"])
def test_subcenter_shapes(arch, k):
    net = make(arch, subcenters=k).train()
    assert net.arcface.kernel.shape == (EMB, NUM_CLASSES * k)
    x, y = torch.randn(4, 3, 112, 112), torch.randint(0, NUM_CLASSES, (4,))
    assert net(x, y).shape == (4, NUM_CLASSES)
    assert net.eval()(x).shape == (4, NUM_CLASSES)


def test_subcenter_max_then_margin():
    """Class cosine = max over the class's own K columns (class-major order); margin after the max."""
    k = 3
    head = ArcFace(2, 2, s=1.0, m=0.1, subcenters=k)
    with torch.no_grad():                              # class 0: columns 0..2, class 1: columns 3..5
        head.kernel.copy_(torch.tensor([[1.0, 0.0, 0.6, 0.0, -1.0, 0.0],
                                        [0.0, 1.0, 0.8, -1.0, 0.0, 0.0]]))
    emb = F.normalize(torch.tensor([[0.6, 0.8], [0.0, -1.0]]), dim=1)
    cos = head.cosine(emb)
    # sample 0: class 0 sub-centers give 0.6, 0.8, 1.0 -> 1.0; class 1 give -0.8, -0.6, 0 -> 0
    # sample 1: class 0 give 0, -1, -0.8 -> 0; class 1 give 1, 0, 0 -> 1
    expected = torch.tensor([[1.0, 0.0], [0.0, 1.0]]).clamp(-1 + head.eps, 1 - head.eps)
    assert torch.allclose(cos, expected, atol=1e-6)
    y = torch.tensor([0, 1])
    out = head(emb, y)
    true = F.one_hot(y, 2).bool()
    assert torch.allclose(out[true], torch.cos(cos[true].acos() + 0.1), atol=1e-6)
    assert torch.allclose(out[~true], cos[~true], atol=1e-6)


def test_subcenter_gradient_only_to_winner():
    """Max pooling: for one sample, only the winning sub-center of each class gets a gradient."""
    torch.manual_seed(0)
    head = ArcFace(EMB, NUM_CLASSES, s=4.0, m=0.1, subcenters=3)
    emb = F.normalize(torch.randn(1, EMB), dim=1)
    y = torch.tensor([2])
    F.cross_entropy(head(emb, y), y).backward()
    used = head.kernel.grad.abs().sum(dim=0).view(NUM_CLASSES, 3) > 0
    assert (used.sum(dim=1) == 1).all()
    winner = (emb @ F.normalize(head.kernel, dim=0)).view(NUM_CLASSES, 3).argmax(dim=1)
    assert torch.equal(used.float().argmax(dim=1), winner)
