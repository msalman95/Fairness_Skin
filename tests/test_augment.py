"""Tests for scripts/augment.py. Run: python -m pytest tests/test_augment.py

The expected values were taken one time from the paper code's AutoAugment and
Cutout_v0 (dataloaders/data_utils.py of Group-Interference-Marking), so these
tests check that our code makes the same random choices as the paper code,
without needing that code here.
"""
import random

import numpy as np
import pytest
import torchvision.transforms as T
from PIL import Image

from scripts import augment as A

# Seeds 0..23: random.seed(s); AutoAugment()(img) -> the ops applied, each
# followed by its sampled value (ops with no magnitude have no value).
PAPER_TRACE = [
    (),
    ('Equalize',),
    ('Rotate', -15.833655, 'TranslateX', 0.435858),
    ('Brightness', 1.88487),
    (),
    ('Color', 0.22428),
    (),
    ('TranslateX', 0.27628),
    ('Brightness', 1.754761),
    (),
    ('AutoContrast',),
    (),
    ('AutoContrast',),
    ('Equalize',),
    (),
    ('Color', 0.772478, 'Brightness', 1.537541),
    ('AutoContrast',),
    ('Equalize',),
    ('ShearY', 0.14693, 'Posterize', 7.180765),
    ('TranslateY', 0.443693, 'TranslateY', 0.380619),
    ('Equalize',),
    (),
    ('AutoContrast', 'Equalize'),
    ('AutoContrast',),
]


def _image(size=32, seed=0):
    r = np.random.RandomState(seed)
    return Image.fromarray(r.randint(0, 256, (size, size, 3), dtype=np.uint8))


def test_policy_is_torchvision_cifar10():
    tv = T.AutoAugment(T.AutoAugmentPolicy.CIFAR10)._get_policies(T.AutoAugmentPolicy.CIFAR10)
    assert len(A.CIFAR10_POLICY) == len(tv) == 25
    for ours, ((n1, p1, m1), (n2, p2, m2)) in zip(A.CIFAR10_POLICY, tv):
        assert ours[0::3] == (n1, n2)
        assert ours[1::3] == pytest.approx((p1, p2))
        for m_ours, m_tv in zip(ours[2::3], (m1, m2)):
            assert m_tv is None or m_ours == m_tv


@pytest.mark.parametrize("op,m,lo,hi", [
    ("Rotate", 2, -18.0, -12.0),
    ("ShearY", 8, 0.18, 0.24),
    ("TranslateX", 9, 120 / 331, 150 / 331),
    ("Solarize", 2, 51.2, 76.8),
    ("Posterize", 7, 6.8, 7.2),
    ("Contrast", 6, 1.18, 1.36),
])
def test_magnitude_bins(op, m, lo, hi):
    assert A.magnitude_bin(op, m) == pytest.approx((lo, hi))


def test_same_random_choices_as_paper(monkeypatch):
    log = []
    for name, fn in list(A.OPS.items()):
        monkeypatch.setitem(A.OPS, name,
                            lambda img, m, name=name, fn=fn: (log.append(name), fn(img, m))[1])
    uniform = random.uniform

    def logged_uniform(a, b):
        v = uniform(a, b)
        log.append(round(float(v), 6))
        return v
    monkeypatch.setattr(A.random, "uniform", logged_uniform)
    img = Image.fromarray(np.full((32, 32, 3), 100, np.uint8))
    for seed, expected in enumerate(PAPER_TRACE):
        log.clear()
        random.seed(seed)
        A.AutoAugment()(img)
        assert tuple(log) == expected, f"seed {seed}"


@pytest.mark.parametrize("op", sorted(A.OPS))
def test_ops_keep_size_and_mode(op):
    img = _image(40)
    for m in range(10):
        out = A.OPS[op](img, m)
        assert out.size == img.size and out.mode == "RGB"


def test_translate_and_fill():
    img = Image.fromarray(np.full((20, 20, 3), 200, np.uint8))
    random.seed(0)
    a = np.asarray(A.OPS["TranslateX"](img, 9))    # shift of 0.36..0.45 of the width
    assert (a[:, -7:] == 0).all() and (a[:, :10] == 200).all()


def test_cutout_patch():
    img = Image.fromarray(np.full((112, 112, 3), 255, np.uint8))
    sizes = []
    for seed in range(500):
        np.random.seed(seed)
        y, x = np.random.randint(112), np.random.randint(112)     # same draws as Cutout
        np.random.seed(seed)
        a = np.asarray(A.Cutout(1, 16)(img))
        zero = (a == 0).all(axis=2)
        assert (a[~zero] == 255).all()
        ys, xs = np.nonzero(zero)
        assert (ys.min(), ys.max() + 1) == (max(0, y - 8), min(112, y + 8))
        assert (xs.min(), xs.max() + 1) == (max(0, x - 8), min(112, x + 8))
        sizes.append(zero.sum())
    assert max(sizes) == 256 and min(sizes) < 256         # clipped at the border
