"""AutoAugment (CIFAR-10 policy) and Cutout, written for this repo.

Methods:
    AutoAugment: Cubuk et al., "AutoAugment: Learning Augmentation Strategies
        from Data", CVPR 2019 (arXiv:1805.09501). We use its 25 CIFAR-10
        sub-policies (the same list and probabilities as torchvision's
        AutoAugmentPolicy.CIFAR10).
    Cutout: DeVries and Taylor, "Improved Regularization of Convolutional
        Neural Networks with Cutout", arXiv:1708.04552, 2017.

To replicate the paper we follow (Group-Conditioned Representation Modulation),
the magnitudes, interpolation, fill and Cutout settings here give the same
behaviour as the paper code's AutoAugment and Cutout_v0. That behaviour is NOT
the same as torchvision's AutoAugment or the original AutoAugment code:

  * Magnitude: each op has a range [lo, hi] cut into 10 equal bins. Magnitude m
    (0..9) draws a value uniformly from bin m. The sign comes from the bin
    (e.g. Rotate m=2 -> -18..-12 degrees), not from a random sign flip.
  * Solarize threshold is in [0, 256] increasing with m (m=2 -> 51..77, a strong
    solarize). In the original code and torchvision a higher m lowers the threshold.
  * Posterize bits are in [4, 8] increasing with m (m=7 -> 7 bits).
  * Geometric ops use a cubic spline (scipy.ndimage, order 3) with black fill.
  * "ShearY" moves pixels along the width axis (the shift depends on the row).

Both classes use Python's `random` (AutoAugment) and `numpy.random` (Cutout);
seed_worker() in datasets.py seeds both in each DataLoader worker.
"""
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from scipy import ndimage

# (op1, p1, m1, op2, p2, m2). Magnitude-free ops (AutoContrast, Equalize, Invert)
# ignore m; it is kept only to make each row the same shape.
CIFAR10_POLICY = (
    ("Invert", 0.1, 7, "Contrast", 0.2, 6),
    ("Rotate", 0.7, 2, "TranslateX", 0.3, 9),
    ("Sharpness", 0.8, 1, "Sharpness", 0.9, 3),
    ("ShearY", 0.5, 8, "TranslateY", 0.7, 9),
    ("AutoContrast", 0.5, 8, "Equalize", 0.9, 2),
    ("ShearY", 0.2, 7, "Posterize", 0.3, 7),
    ("Color", 0.4, 3, "Brightness", 0.6, 7),
    ("Sharpness", 0.3, 9, "Brightness", 0.7, 9),
    ("Equalize", 0.6, 5, "Equalize", 0.5, 1),
    ("Contrast", 0.6, 7, "Sharpness", 0.6, 5),
    ("Color", 0.7, 7, "TranslateX", 0.5, 8),
    ("Equalize", 0.3, 7, "AutoContrast", 0.4, 8),
    ("TranslateY", 0.4, 3, "Sharpness", 0.2, 6),
    ("Brightness", 0.9, 6, "Color", 0.2, 8),
    ("Solarize", 0.5, 2, "Invert", 0.0, 3),
    ("Equalize", 0.2, 0, "AutoContrast", 0.6, 0),
    ("Equalize", 0.2, 8, "Equalize", 0.6, 4),
    ("Color", 0.9, 9, "Equalize", 0.6, 6),
    ("AutoContrast", 0.8, 4, "Solarize", 0.2, 8),
    ("Brightness", 0.1, 3, "Color", 0.7, 0),
    ("Solarize", 0.4, 5, "AutoContrast", 0.9, 3),
    ("TranslateY", 0.9, 9, "TranslateY", 0.7, 9),
    ("AutoContrast", 0.9, 2, "Solarize", 0.8, 3),
    ("Equalize", 0.8, 8, "Invert", 0.1, 3),
    ("TranslateY", 0.7, 9, "AutoContrast", 0.9, 1),
)

# Value range [lo, hi] of each op with a magnitude (translate: fraction of the size).
MAGNITUDE_RANGES = {
    "ShearX": (-0.3, 0.3),
    "ShearY": (-0.3, 0.3),
    "TranslateX": (-150 / 331, 150 / 331),
    "TranslateY": (-150 / 331, 150 / 331),
    "Rotate": (-30.0, 30.0),
    "Solarize": (0.0, 256.0),
    "Posterize": (4.0, 8.0),
    "Contrast": (0.1, 1.9),
    "Color": (0.1, 1.9),
    "Brightness": (0.1, 1.9),
    "Sharpness": (0.1, 1.9),
}
NUM_BINS = 10


def magnitude_bin(op, m):
    """Lower and upper value of bin m (0..9) of op's range."""
    edges = np.linspace(*MAGNITUDE_RANGES[op], NUM_BINS + 1)
    return edges[m], edges[m + 1]


def sample_magnitude(op, m):
    return random.uniform(*magnitude_bin(op, m))


def _affine(img, matrix, offset=(0.0, 0.0)):
    """Warp an RGB PIL image with a 2x2 matrix in (row, col) coordinates about
    the point (H/2 + 0.5, W/2 + 0.5). Each output pixel o takes the input value
    at matrix @ (o - c) + c + offset (cubic spline, black outside)."""
    a = np.asarray(img)
    c = np.array([a.shape[0] / 2 + 0.5, a.shape[1] / 2 + 0.5])
    matrix = np.asarray(matrix, dtype=float)
    shift = c - matrix @ c + np.asarray(offset, dtype=float)
    out = np.stack([ndimage.affine_transform(a[:, :, ch], matrix, shift)
                    for ch in range(a.shape[2])], axis=2)
    return Image.fromarray(out)


def _shear_x(img, m):      # input row = row + s * col
    return _affine(img, [[1, sample_magnitude("ShearX", m)], [0, 1]])


def _shear_y(img, m):      # input col = col + s * row
    return _affine(img, [[1, 0], [sample_magnitude("ShearY", m), 1]])


def _translate_x(img, m):  # shift along the width
    w = np.asarray(img).shape[1]
    return _affine(img, np.eye(2), (0.0, w * sample_magnitude("TranslateX", m)))


def _translate_y(img, m):  # shift along the height
    h = np.asarray(img).shape[0]
    return _affine(img, np.eye(2), (h * sample_magnitude("TranslateY", m), 0.0))


def _rotate(img, m):
    t = np.deg2rad(sample_magnitude("Rotate", m))
    return _affine(img, [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def _enhance(enhancer, op):
    return lambda img, m: enhancer(img).enhance(sample_magnitude(op, m))


OPS = {
    "ShearX": _shear_x,
    "ShearY": _shear_y,
    "TranslateX": _translate_x,
    "TranslateY": _translate_y,
    "Rotate": _rotate,
    "AutoContrast": lambda img, m: ImageOps.autocontrast(img),
    "Invert": lambda img, m: ImageOps.invert(img),
    "Equalize": lambda img, m: ImageOps.equalize(img),
    "Solarize": lambda img, m: ImageOps.solarize(img, sample_magnitude("Solarize", m)),
    "Posterize": lambda img, m: ImageOps.posterize(
        img, int(round(sample_magnitude("Posterize", m)))),
    "Contrast": _enhance(ImageEnhance.Contrast, "Contrast"),
    "Color": _enhance(ImageEnhance.Color, "Color"),
    "Brightness": _enhance(ImageEnhance.Brightness, "Brightness"),
    "Sharpness": _enhance(ImageEnhance.Sharpness, "Sharpness"),
}


class AutoAugment:
    """Pick one sub-policy uniformly; apply each of its two ops with its probability.
    Input and output: RGB PIL image."""

    def __init__(self, policy=CIFAR10_POLICY):
        self.policy = policy

    def __call__(self, img):
        op1, p1, m1, op2, p2, m2 = self.policy[random.randrange(len(self.policy))]
        if random.random() < p1:
            img = OPS[op1](img, m1)
        if random.random() < p2:
            img = OPS[op2](img, m2)
        return img

    def __repr__(self):
        return f"{type(self).__name__}(CIFAR-10 policy, {len(self.policy)} sub-policies)"


class Cutout:
    """Set n_holes squares of length x length pixels to 0 (black). Each centre is
    uniform over the image; a square that crosses the border is clipped, so it can
    be smaller. Input and output: RGB PIL image (applied before ToTensor)."""

    def __init__(self, n_holes=1, length=16):
        self.n_holes, self.length = n_holes, length

    def __call__(self, img):
        a = np.array(img)
        h, w = a.shape[:2]
        for _ in range(self.n_holes):
            y, x = np.random.randint(h), np.random.randint(w)
            y1, y2 = max(0, y - self.length // 2), min(h, y + self.length // 2)
            x1, x2 = max(0, x - self.length // 2), min(w, x + self.length // 2)
            a[y1:y2, x1:x2] = 0
        return Image.fromarray(a)

    def __repr__(self):
        return f"{type(self).__name__}(n_holes={self.n_holes}, length={self.length})"
