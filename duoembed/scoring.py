"""Paper scoring primitives for pre-normalized embeddings; no trial generation."""
import numpy as np


def align_to_clean(mixed, clean):
    """Return mixed [N,2,D] in isolated query order, never enrollment order."""
    mixed, clean = np.asarray(mixed), np.asarray(clean)
    if mixed.shape != clean.shape or mixed.ndim != 3 or mixed.shape[1] != 2:
        raise ValueError('Expected two matching [N, 2, D] arrays')
    delta = (mixed[:, 0] - mixed[:, 1]) * (clean[:, 0] - clean[:, 1])
    return np.where((delta.sum(-1) < 0)[:, None, None], mixed[:, ::-1], mixed)


def presence(slots, enrollment):
    """Maximum cosine per enrolled speaker, without oracle alignment."""
    return (np.asarray(slots) @ np.asarray(enrollment).T).max(axis=-2)


def pair_hits(slots, centers, reference):
    """Per-query exact pair hits; supply query-specific [N,K,D] solo centers."""
    scores = np.asarray(slots) @ np.swapaxes(centers, -1, -2)
    labels = np.asarray(reference)
    if scores.ndim != 3 or scores.shape[1] != 2 or labels.shape != scores.shape[:2]:
        raise ValueError('Expected two slots and two reference IDs per query')
    if (labels[:, 0] == labels[:, 1]).any():
        raise ValueError('Reference identities must be distinct')
    predictions = scores.argmax(-1)
    return (np.sort(predictions, axis=1) == np.sort(labels, axis=1)).all(1)


def eer_percent(targets, scores):
    """Linearly interpolate FAR=FRR, processing tied scores together."""
    labels, scores = np.asarray(targets), np.asarray(scores)
    if (labels.shape != scores.shape or not np.isin(labels, [0, 1]).all()
            or not np.isfinite(scores).all() or np.unique(labels).size != 2):
        raise ValueError('Need finite scores and both binary classes of matching shape')
    scores = scores.ravel()
    order = np.argsort(scores)[::-1]
    last = np.r_[scores[order][1:] != scores[order][:-1], True]
    y = labels.ravel()[order].astype(float)
    far = np.r_[0., (1-y).cumsum()[last]/(1-y).sum()]
    frr = np.r_[1., 1-y.cumsum()[last]/y.sum()]
    return 100 * np.interp(0., far-frr, far)
