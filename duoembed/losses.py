"""Shared two-source PIT and the Stage 1/2 training objective."""
import math

import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = {1: (1., .5, .5, 1., .1), 2: (1., .3, .3, 1.5, .1)}


class AAMSoftmax(nn.Module):
    """Summed angular-margin softmax for aligned, valid speaker labels."""

    def __init__(self, num_classes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, 192))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        valid = labels >= 0
        selected = embeddings[valid].float()
        if not len(selected):
            return selected.sum()
        labels = labels[valid]
        cosine = F.linear(F.normalize(selected), F.normalize(self.weight.float()))
        target = cosine.gather(1, labels[:, None]).clamp(-1 + 1e-6, 1 - 1e-6)
        m = .2
        adjusted = target * math.cos(m) - (1 - target.square()).sqrt() * math.sin(m)
        adjusted = torch.where(target > math.cos(math.pi - m), adjusted,
                               target - math.sin(math.pi - m) * m)
        logits = cosine.scatter(1, labels[:, None], adjusted) * 30
        return F.cross_entropy(logits, labels, reduction='sum')


def clean_targets(model, clean, classes):
    """Convert isolated [B, 2, 16000] sources to slotwise CMN targets."""
    from .frontend import window_cmn
    features = window_cmn(model.log_mel(clean.flatten(0, 1))).transpose(1, 2)
    return features.reshape(-1, 2, 80, 100).masked_fill(classes.lt(0)[..., None, None], 0.)


def training_loss(output, teacher, frames, clean_mel, classes, overlap, classifier, stage=1):
    """Return total loss, a dict of unweighted losses, and per-window swap flags."""
    if stage not in WEIGHTS or output.mel_hat is None:
        raise ValueError('Use stage 1 or 2 and reconstruct=True with a full model')
    emb, act, mel = (tensor.float() for tensor in output)
    if (teacher.shape != emb.shape or frames.shape != act.shape or clean_mel.shape != mel.shape
            or classes.shape != emb.shape[:2] or overlap.shape != emb.shape[:1]):
        raise ValueError('Expected aligned batches of two sources and one overlap flag per window')
    frames = frames.float()
    valid = classes >= 0
    counts = valid.sum(1).clamp_min(1)

    def cost(t, f, m, mask):
        distance = 1 - F.cosine_similarity(emb, t, dim=-1)
        kd = (distance * mask).sum(1) / counts
        reconstruction = (mel - m).abs().mean((1, 2, 3))
        activity = F.binary_cross_entropy_with_logits(act, f, reduction='none').mean((1, 2))
        return kd + .5 * reconstruction + .3 * activity

    with torch.no_grad():
        direct = cost(teacher, frames, clean_mel, valid)
        reverse = cost(teacher.flip(1), frames.flip(1), clean_mel.flip(1), valid.flip(1))
        swap = reverse < direct

    def align(x):
        return torch.where(swap.view(-1, *([1] * (x.ndim - 1))), x.flip(1), x)

    denominator = valid.sum().clamp_min(1)
    distance = 1 - F.cosine_similarity(emb, align(teacher), dim=-1)
    separation = (F.cosine_similarity(emb[:, 0], emb[:, 1]) - .15).relu()
    terms = {
        'distill': (distance * align(valid)).sum() / denominator,
        'aam': classifier(emb, align(classes)) / denominator,
        'mel': (mel - align(clean_mel)).abs().mean(),
        'act': F.binary_cross_entropy_with_logits(act, align(frames)),
        'sep': (separation * overlap).sum() / overlap.sum().clamp_min(1),
    }
    total = sum(w * value for w, value in zip(WEIGHTS[stage], terms.values()))
    return total, terms, swap
