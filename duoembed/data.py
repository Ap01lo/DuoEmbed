"""Public manifest adapter and deterministic one-second training windows."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import wave

import numpy as np
import torch
from torch.utils.data import Dataset

RATE = 16_000


def _fields(row, required, optional=()):
    if not isinstance(row, dict):
        raise ValueError('expected an object')
    missing = set(required) - row.keys()
    extra = row.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f'missing {sorted(missing)}, unknown {sorted(extra)}')


def _text(value):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError('expected a non-empty string without surrounding whitespace')
    return value


def _integer(n):
    if type(n) is not int or n < 0:
        raise ValueError(f'expected a non-negative integer, got {n!r}')
    return n


def _wav_size(path):
    with wave.open(str(path), 'rb') as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f'{path}: expected mono 16 kHz PCM16 WAV')
        n = f.getnframes()
        if n == 0:
            raise ValueError(f'{path}: empty WAV')
        f.setpos(n - 1)
        if len(f.readframes(1)) != 2:
            raise ValueError(f'{path}: truncated WAV')
        return n


def _audio(path, start, length):
    with wave.open(str(path), 'rb') as f:
        f.setpos(start)
        pcm = f.readframes(length)
    if len(pcm) != length * 2:
        raise ValueError(f'{path}: short audio read')
    return np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0


@lru_cache(maxsize=1024)
def _teacher(path):
    x = np.load(path, allow_pickle=False, mmap_mode='r')
    if isinstance(x, np.lib.npyio.NpzFile):
        x.close()
        raise ValueError(f'{path}: teacher must be one NPY array, not a ZIP archive')
    if x.ndim not in (1, 2) or x.shape[-1] != 192 or not x.size or x.dtype.kind != 'f':
        raise ValueError(f'{path}: expected float [192] or [N,192] teacher array')
    x = x.reshape(-1, 192).astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError(f'{path}: zero or non-finite teacher vector')
    center = (x / norms).mean(0)
    norm = np.linalg.norm(center)
    if norm < 1e-10:
        raise ValueError(f'{path}: degenerate teacher center')
    return (center / norm).astype(np.float32)


def _intervals(value):
    if not isinstance(value, list) or not value:
        raise ValueError('activity must be a nonempty list of sample intervals')
    end = 0
    for span in value:
        if not isinstance(span, list) or len(span) != 2:
            raise ValueError('activity requires [begin,end] pairs')
        a, b = map(_integer, span)
        if not end <= a < b <= RATE:
            raise ValueError('expected sorted disjoint activity within [0,16000)')
        end = b
    return value


def _unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError('duplicate JSON key')
    return row


def read_manifest(path):
    """Resolve paths relative to the manifest and check each entry before use."""
    path = Path(path).resolve()
    _teacher.cache_clear()  # Validation must not trust vectors from a previous run.
    sizes, owners, meeting_teachers = {}, {}, {}
    rows = []

    def file(value, suffix):
        p = (path.parent / _text(value)).resolve()
        if p.suffix.lower() != suffix or not p.is_file():
            raise ValueError(f'expected existing {suffix} file: {p}')
        return p

    def audio(row, key, start, required):
        p = row[key] = file(row[key], '.wav')
        if p not in sizes:
            sizes[p] = _wav_size(p)
        if sizes[p] < start + required:
            raise ValueError(f'{p}: too short for requested range')
        return sizes[p]

    def identity(row, kind):
        name = _text(row['speaker'])
        p = row['teacher'] = file(row['teacher'], '.npy')
        if owners.setdefault(p, (kind, name)) != (kind, name):
            raise ValueError(f'{p}: teacher reused for different identities')
        if kind == 'meeting' and meeting_teachers.setdefault(name, p) != p:
            raise ValueError(f'{name}: use one consistent meeting teacher file')
        _teacher(p)

    with path.open(encoding='utf-8') as stream:
        for number, text in enumerate(stream, 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text, object_pairs_hook=_unique)
                kind = row['kind']
                start = _integer(row.get('start', 0))
                if kind == 'source':
                    _fields(row, ('kind', 'speaker', 'wav', 'teacher'), ('start', 'end'))
                    size = audio(row, 'wav', start, RATE)
                    end = row['end'] = _integer(row.get('end', size))
                    if not start + RATE <= end <= size:
                        raise ValueError('source range must contain >= 1 s and fit WAV')
                    identity(row, kind)
                elif kind == 'meeting':
                    _fields(row, ('kind', 'near', 'far', 'sources'), ('start',))
                    for key in ('near', 'far'):
                        audio(row, key, start, RATE)
                    if row['near'] == row['far']:
                        raise ValueError('near and far must be different WAV files')
                    sources = row['sources']
                    if not isinstance(sources, list) or not 1 <= len(sources) <= 2:
                        raise ValueError('meeting requires one or two sources')
                    for src in sources:
                        _fields(src, ('speaker', 'wav', 'teacher', 'activity'))
                        audio(src, 'wav', start, RATE)
                        identity(src, kind)
                        _intervals(src['activity'])
                    if len({s['speaker'] for s in sources}) != len(sources):
                        raise ValueError('duplicate meeting speaker')
                elif kind in ('noise', 'rir'):
                    _fields(row, ('kind', 'wav'))
                    row['length'] = audio(row, 'wav', 0, RATE if kind == 'noise' else 1)
                    if kind == 'rir' and not _audio(row['wav'], 0, min(RATE, row['length'])).any():
                        raise ValueError('silent impulse response')
                else:
                    raise ValueError(f'unknown kind {kind!r}')
                row['start'] = start
                rows.append(row)
            except (KeyError, TypeError, ValueError, OSError, EOFError, wave.Error) as error:
                raise ValueError(f'{path}:{number}: {error}') from error
    return rows


def _example(waveform, clean, teacher, labels, active):
    frames = active[:, -4000:].reshape(2, 5, 800).sum(-1) >= 400
    return dict(waveform=torch.from_numpy(waveform), clean=torch.from_numpy(clean),
                teacher=torch.from_numpy(teacher), frames=torch.from_numpy(frames.astype(np.float32)),
                classes=torch.tensor(labels, dtype=torch.long),
                overlap=torch.tensor(bool((active[0] & active[1]).any())))


def _empty():
    return (np.zeros((2, RATE), np.float32), np.zeros((2, 192), np.float32),
            [-1, -1], np.zeros((2, RATE), bool))


def _rms(x):
    return max(float(np.sqrt(np.mean(x * x))), 1e-7)


def _sample(rng, rows):
    return rows[rng.integers(len(rows))]


class TrainingDataset(Dataset):
    """Index-local RNG makes the sample independent of DataLoader worker order."""

    def __init__(self, manifest, stage=1, windows=250000, seed=42):
        if stage not in (1, 2) or not _integer(windows):
            raise ValueError('expected stage 1 or 2 and positive windows')
        self.stage, self.windows, self.seed = stage, windows, _integer(seed)
        self.bank = defaultdict(list)
        self.meetings, self.noise, self.rir = [], [], []
        centers = {}
        for row in read_manifest(manifest):
            if row['kind'] == 'source':
                self.bank[row['speaker']].append(row)
            elif row['kind'] == 'meeting':
                self.meetings.append(row)
                for src in row['sources']:
                    centers[src['speaker']] = src['teacher']
            elif row['kind'] == 'noise':
                self.noise.append(row)
            else:
                self.rir.append(row)
        if len(self.bank) < 2:
            raise ValueError('at least two distinct source speakers are required')
        if stage == 2 and not self.meetings:
            raise ValueError('stage 2 requires paired meeting windows')
        self.names = sorted(self.bank)
        self.class_names = ['source:' + name for name in self.names]
        self.meeting_ids = {}
        self.centers = {}
        if stage == 2:
            for name in sorted(centers):
                label = self.meeting_ids[name] = len(self.class_names)
                self.class_names.append('meeting:' + name)
                self.centers[label] = centers[name]
        self.num_classes = len(self.class_names)
        self.set_epoch(0)

    def initial_centers(self):
        return {i: torch.from_numpy(_teacher(p).copy()) for i, p in self.centers.items()}

    def __len__(self):
        return self.windows

    def set_epoch(self, epoch):
        self.epoch = _integer(epoch)
        if self.stage == 2:
            rng = np.random.default_rng([self.seed, epoch, 1])
            n = (self.windows + 1) // 4
            self.order = rng.choice(len(self.meetings), n, replace=n > len(self.meetings))

    def __getitem__(self, index):
        if not 0 <= index < self.windows:
            raise IndexError(index)
        if self.stage == 2 and index % 4 >= 2:
            row = self.meetings[self.order[index // 4]]
            clean, teacher, labels, active = _empty()
            for i, src in enumerate(row['sources']):
                clean[i] = _audio(src['wav'], row['start'], RATE)
                teacher[i] = _teacher(src['teacher'])
                labels[i] = self.meeting_ids[src['speaker']]
                for a, b in src['activity']:
                    active[i, a:b] = True
            channel = 'near' if index % 4 == 2 else 'far'
            return _example(_audio(row[channel], row['start'], RATE), clean, teacher, labels, active)
        rng = np.random.default_rng([self.seed, self.epoch, 0, int(index)])
        return self._synthetic(rng)

    def _synthetic(self, rng):
        clean, teacher, labels, active = _empty()
        mode = rng.integers(100)
        cut = int(rng.integers(1, 20)) * 800
        # Noise 2%, silence 8%, solo 30%, full 30%, onset/offset/switch 10% each.
        if mode < 10:
            spans = []
        elif mode < 40:
            spans = [(0, RATE)]
        elif mode < 70:
            spans = [(0, RATE), (0, RATE)]
        elif mode < 80:
            spans = [(0, RATE), (cut, RATE)]
        elif mode < 90:
            spans = [(0, RATE), (0, cut)]
        else:
            spans = [(0, cut), (cut, RATE)]
        ids = rng.choice(len(self.names), len(spans), replace=False)
        for i, (a, b) in enumerate(spans):
            labels[i] = int(ids[i])
            src = _sample(rng, self.bank[self.names[ids[i]]])
            start = int(rng.integers(src['start'], src['end'] - (b - a) + 1))
            x = _audio(src['wav'], start, b - a)
            if not x.any():
                raise ValueError(f"silent crop in {src['wav']}; supply speech-active ranges")
            gain = .06 * (10 ** (-float(rng.uniform(0, 5)) / 20) if i else 1.)
            clean[i, a:b] = x * (gain / _rms(x))
            teacher[i] = _teacher(src['teacher'])
            active[i, a:b] = True
        signal = clean.sum(0)
        if spans and self.rir and rng.random() < .5:
            row = _sample(rng, self.rir)
            ir = _audio(row['wav'], 0, min(RATE, row['length']))
            ir = ir[np.argmax(np.abs(ir)):]
            wet = np.fft.irfft(np.fft.rfft(signal, 32768) * np.fft.rfft(ir, 32768), 32768)[:RATE]
            signal = (wet * (_rms(signal) / _rms(wet))).astype(np.float32)
        if mode < 2 or (spans and rng.random() < .5):
            if self.noise:
                row = _sample(rng, self.noise)
                start = int(rng.integers(row['length'] - RATE + 1))
                noise = _audio(row['wav'], start, RATE)
            else:
                noise = rng.standard_normal(RATE, dtype=np.float32)
            level = _rms(signal) * 10 ** (-float(rng.uniform(5, 25)) / 20) if spans else .03
            signal += noise * (level / _rms(noise))
        signal /= max(1., float(np.abs(signal).max()) / .98)
        return _example(signal, clean, teacher, labels, active)
