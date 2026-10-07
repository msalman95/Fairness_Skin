"""Tests for the FairAdaBN model in scripts/models.py.
Run: python -m pytest tests/test_models_fairadabn.py

The source weights are a randomly initialized torchvision resnet18 (no download),
with random BN values, so that a copied BN can be told apart from a default one.
"""
import pytest
import torch
from torchvision import models

from scripts.models import ResNet18FairAdaBN, load_fairadabn_weights

NUM_CLASSES = 8


def random_resnet18():
    torch.manual_seed(0)
    ref = models.resnet18(weights=None)
    ref.fc = torch.nn.Linear(512, NUM_CLASSES)
    with torch.no_grad():
        for m in ref.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.uniform_(0.5, 1.5); m.bias.uniform_(-0.2, 0.2)
                m.running_mean.uniform_(-0.2, 0.2); m.running_var.uniform_(0.5, 1.5)
    return ref.eval()


def bn_layers(net):
    return [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]


def test_keys_follow_torchvision():
    """Every torchvision key exists, as is or with one group index per group."""
    net = ResNet18FairAdaBN(NUM_CLASSES, num_groups=2)
    tgt = set(net.state_dict())
    expected = set()
    for k in models.resnet18(weights=None).state_dict():
        if k in tgt:
            expected.add(k)
        else:
            head, leaf = k.rsplit(".", 1)
            expected |= {f"{head}.0.{leaf}", f"{head}.1.{leaf}"}
    assert expected == tgt
    # per-group BN on the main path only: 8 blocks x 2 BNs x 2 groups,
    # plus the shared stem BN and 3 shared shortcut BNs
    assert len(bn_layers(net)) == 8 * 2 * 2 + 1 + 3


@pytest.mark.parametrize("group", [0, 1])
def test_copy_bn_matches_torchvision(group):
    """copy_bn=True: in eval mode, both groups give the torchvision outputs."""
    ref = random_resnet18()
    net = ResNet18FairAdaBN(NUM_CLASSES, num_groups=2)
    load_fairadabn_weights(net, ref.state_dict(), copy_bn=True)
    net.fc.load_state_dict(ref.fc.state_dict())       # the loader keeps fc
    net.eval()
    x = torch.randn(3, 3, 112, 112)
    with torch.no_grad():
        assert torch.allclose(net(x, group), ref(x), atol=1e-5)


def test_no_copy_bn_is_conv_only():
    """copy_bn=False (released code): conv weights copied, every BN at default init, fc kept."""
    ref = random_resnet18()
    net = ResNet18FairAdaBN(NUM_CLASSES, num_groups=2)
    fc_before = net.fc.weight.clone()
    load_fairadabn_weights(net, ref.state_dict(), copy_bn=False)
    sd, src = net.state_dict(), ref.state_dict()
    for k in ("conv1.weight", "layer1.0.conv2.weight", "layer3.0.downsample.0.weight"):
        assert torch.equal(sd[k], src[k])
    for m in bn_layers(net):
        assert torch.all(m.weight == 1) and torch.all(m.bias == 0)
        assert torch.all(m.running_mean == 0) and torch.all(m.running_var == 1)
    assert torch.equal(net.fc.weight, fc_before)


def test_group_routing_updates_only_that_group():
    """A train-mode forward with group 1 changes the running stats of group 1 only."""
    torch.manual_seed(0)
    net = ResNet18FairAdaBN(NUM_CLASSES, num_groups=2).train()
    blk = net.layer2[1]
    before = [blk.bn1[g].running_mean.clone() for g in (0, 1)]
    stem_before = net.bn1.running_mean.clone()
    net(torch.randn(4, 3, 112, 112), 1)
    assert torch.equal(blk.bn1[0].running_mean, before[0])
    assert not torch.equal(blk.bn1[1].running_mean, before[1])
    assert not torch.equal(net.bn1.running_mean, stem_before)   # shared stem BN


def test_groups_give_different_outputs():
    net = ResNet18FairAdaBN(NUM_CLASSES, num_groups=2)
    with torch.no_grad():
        net.layer4[1].bn2[1].bias.fill_(1.0)
    net.eval()
    x = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        assert not torch.allclose(net(x, 0), net(x, 1))


def test_bad_group():
    net = ResNet18FairAdaBN(NUM_CLASSES, num_groups=2)
    with pytest.raises(ValueError):
        net(torch.randn(1, 3, 112, 112), 2)
