"""Convert private CLI results to local viewer JSON. Do not publish speaker vectors."""
import argparse
import json
from pathlib import Path

import numpy as np


def convert(source, output):
    with np.load(source, allow_pickle=False) as data:
        e, a, starts = (data[key] for key in ('embeddings', 'activity', 'start_samples'))
    n = len(e)
    if not (1 <= n <= 2000 and e.shape == (n, 2, 192) and a.shape == (n, 2, 5)):
        raise ValueError('Expected 1–2000 windows with two embeddings and two activity tracks')
    if not np.array_equal(starts, np.arange(n) * 4000):
        raise ValueError('Expected complete 1 s windows beginning at sample 0, hop 4000')
    if not np.isfinite(e).all() or not np.allclose(np.linalg.norm(e, axis=2), 1, atol=.001):
        raise ValueError('Expected finite unit embeddings')
    if not ((a >= 0) & (a <= 1)).all():
        raise ValueError('Expected activity probabilities')
    payload = {'format': 'duoembed-viewer-v1', 'embeddings': e.tolist(), 'activity': a.tolist()}
    with Path(output).open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_npz')
    parser.add_argument('local_json')
    args = parser.parse_args()
    convert(args.input_npz, args.local_json)
