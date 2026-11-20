import math
import numpy as np
import scipy.stats
import torch
from torch.autograd import Variable
import torch.nn as nn
from torch.nn import Module, Parameter
import torch.nn.functional as F
import pandas as pd

class DynamicWeightedCrossEntropy(torch.nn.Module):
    '''
    DWCE of DAL (Mohammad et al., BMVC 2026, arXiv 2611.24597; github.com/msalman95/DAL losses.py).
    Class weights from the class counts of this batch: w_c = B / (n_c * C), 0 for a class not in
    the batch; PyTorch weighted mean. B and C cancel in that mean, so the loss is the mean, over the
    classes in the batch, of the mean CE of each class.
    '''
    def __init__(self, num_classes):
        super(DynamicWeightedCrossEntropy, self).__init__()
        self.num_classes = num_classes

    def forward(self, logits, targets):
        """
        Args:
            logits: Tensor of shape (B, C)
            targets: Tensor of shape (B,) with class indices
        Returns:
            loss: scalar loss value
        """
        device = logits.device
        B = targets.size(0)
        C = self.num_classes

        # Count per class in this batch
        counts = torch.bincount(targets, minlength=C).float().to(device)

        # Compute weights safely: 0 for absent classes
        weights = torch.zeros_like(counts)
        nonzero = counts > 0
        weights[nonzero] = B / (counts[nonzero] * C)

        # Weighted CE
        loss = F.cross_entropy(logits, targets, weight=weights)

        return loss

class Confusion_Loss(torch.nn.Module):
    '''
    Confusion loss built based on the paper 'Invesgating bias and fairness.....' 
    (https://www.repository.cam.ac.uk/bitstream/handle/1810/309834/XuEtAl-ECCV2020W.pdf?sequence=1&isAllowed=y)
    '''
    def __init__(self):
        super(Confusion_Loss, self).__init__()
        self.softmax = nn.Softmax(dim=1)
    def forward(self, output, label=None):
        # output (bs, out_size). label (bs), unused
        log_prediction = torch.log_softmax(output, dim=1)  # (bs, out_size)
        loss = -torch.mean(torch.mean(log_prediction, dim=1), dim=0)
        return loss


class Supervised_Contrastive_Loss(torch.nn.Module):
    '''
    from https://github.com/GuillaumeErhard/Supervised_contrastive_loss_pytorch/blob/main/loss/spc.py
    https://blog.csdn.net/wf19971210/article/details/116715880
    Treat samples in the same labels as the positive samples, others as negative samples

    Reference implementation, with device taken from the input tensors instead of
    an __init__ argument.
    '''
    def __init__(self, temperature=0.1):
        super(Supervised_Contrastive_Loss, self).__init__()
        self.temperature = temperature

    def forward(self, projections, targets, attribute=None):
        # projections (bs, dim), targets (bs)
        device = projections.device
        # similarity matrix/T
        dot_product_tempered = F.cosine_similarity(projections.unsqueeze(1), projections.unsqueeze(0), dim=2)/self.temperature
        exp_dot_tempered = torch.exp(dot_product_tempered - torch.max(dot_product_tempered, dim=1, keepdim=True)[0]) + 1e-5
        # a matrix, same labels are true, others are false
        mask_similar_class = (targets.unsqueeze(1).repeat(1, targets.shape[0]) == targets).to(device)
        # a matrix, diagonal are zeros, others are ones
        mask_anchor_out = (1 - torch.eye(exp_dot_tempered.shape[0], device=device))
        mask_nonsimilar_class = ~mask_similar_class
        # a matrix, same labels are 1, others are 0, and diagonal are zeros
        mask_combined = mask_similar_class * mask_anchor_out
        # num of similar samples for sample
        cardinality_per_samples = torch.sum(mask_combined, dim=1)
        if attribute is not None:
            mask_similar_attr = (attribute.unsqueeze(1).repeat(1, attribute.shape[0]) == attribute).to(device)
            log_prob = -torch.log(exp_dot_tempered / (torch.sum(exp_dot_tempered * mask_nonsimilar_class * mask_similar_attr, dim=1, keepdim=True) + exp_dot_tempered + 1e-5))
        else:
            log_prob = -torch.log(exp_dot_tempered / (torch.sum(exp_dot_tempered * mask_nonsimilar_class, dim=1, keepdim=True) + exp_dot_tempered + 1e-5))
        supervised_contrastive_loss = torch.sum(log_prob * mask_combined)/(torch.sum(cardinality_per_samples) + 1e-5)

        return supervised_contrastive_loss

    
class Orthogonality_Loss(torch.nn.Module):
    '''
    Independence proxy between two L2-normalized embeddings (Sarhan et al., ECCV 2020).
    For unit vectors the inner product is the cosine, so this is the mean squared
    cosine between the task and sensitive embeddings of the same sample; zero when
    every pair is orthogonal.
    '''
    def forward(self, z_t, z_s):
        return (z_t * z_s).sum(dim=1).pow(2).mean()

class ClassBalancedCELoss(torch.nn.Module):
    '''
    Class-balanced softmax cross-entropy (Cui et al., "Class-Balanced Loss Based on
    Effective Number of Samples", CVPR 2019). Not "Balanced Softmax" (Ren et al., 2020).
    Class weight (1 - beta) / (1 - beta^n_c), normalized to sum to num_classes, as in the
    official code. Reduction: sum of weighted per-sample CE divided by the batch size, as in
    the official code (up to its constant 1/C); not the PyTorch weighted mean, which divides
    by the sum of the batch weights.
    samples_per_cls: train images per class, index = class id (train split only).
    '''
    def __init__(self, samples_per_cls, beta=0.9999):
        super(ClassBalancedCELoss, self).__init__()
        n = torch.as_tensor(samples_per_cls, dtype=torch.float64)
        if n.dim() != 1 or (n <= 0).any():
            raise ValueError(f"samples_per_cls must be 1-D and > 0 for every class, got {n.tolist()}")
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        self.beta = beta
        weights = (1.0 - beta) / (1.0 - torch.pow(torch.tensor(beta, dtype=torch.float64), n))
        weights = weights / weights.sum() * len(n)
        self.register_buffer("class_weights", weights.float())

    def forward(self, logits, targets):
        # logits (bs, C), targets (bs) class indices
        ce = F.cross_entropy(logits, targets, reduction="none")
        return (self.class_weights[targets] * ce).mean()
