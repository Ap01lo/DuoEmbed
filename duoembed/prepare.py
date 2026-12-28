"""Prepare a local training manifest; all input data stays on disk."""
import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

import numpy as np

from .data import RATE, TrainingDataset


COLUMNS = ('kind', 'wav', 'speaker', 'teacher', 'start', 'end', 'near', 'far', 'sources')


def _write(rows, output, stage):
    """Validate a temporary sibling before creating the destination exclusively."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the temporary manifest beside its destination for relative audio paths.
    with NamedTemporaryFile('w', encoding='utf-8', dir=output.parent,
                            suffix='.jsonl', delete=False) as stream:
        path = Path(stream.name)
    try:
        with path.open('w', encoding='utf-8') as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
        TrainingDataset(path, stage=stage, windows=4)
        os.link(path, output)  # Atomic, never replaces an existing destination.
    finally:
        path.unlink(missing_ok=True)
    return output


def convert(source, output, stage=1):
    """Convert metadata CSV to JSONL. Never modifies, resamples or copies WAV files."""
    source, output = Path(source).resolve(), Path(output).resolve()

    def paths(row):
        for key in ('wav', 'near', 'far', 'teacher'):
            if key in row:
                row[key] = os.path.relpath(source.parent / row[key], output.parent)

    def rows():
        with source.open(newline='', encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            names = reader.fieldnames or []
            if len(set(names)) != len(names) or 'kind' not in names or set(names) - set(COLUMNS):
                raise ValueError(f'expected unique CSV columns from {COLUMNS}, including kind')
            for row in reader:
                try:
                    if None in row or None in row.values():
                        raise ValueError('field count differs from header')
                    record = {k: v for k, v in row.items() if v != ''}
                    for key in ('start', 'end'):
                        if key in record:
                            record[key] = int(record[key])
                    paths(record)
                    if 'sources' in record:
                        record['sources'] = json.loads(record['sources'])
                        for src in record['sources']:
                            paths(src)
                    yield record
                except (ValueError, TypeError) as error:
                    raise ValueError(f'{source}:{reader.line_num}: {error}') from error
    return _write(rows(), output, stage)


def fixture(directory):
    """Create generated sine waves and placeholder teacher vectors, never real speech."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError('fixture needs a new or empty directory')
    rng = np.random.default_rng(123)
    rows, sources = [], []
    t = np.arange(2 * RATE) / RATE

    def save(name, x):
        with (directory / name).open('xb') as stream, wave.open(stream, 'wb') as f:
            f.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            f.writeframes(np.rint(x * 32767).astype('<i2').tobytes())
        return name

    def vector(name, count):
        name += '.npy'
        with (directory / name).open('xb') as stream:
            np.save(stream, rng.standard_normal((count, 192), dtype=np.float32))
        return name

    mix = np.zeros(RATE)
    for i, hz in enumerate((233, 389)):
        x = .14 * np.sin(2 * np.pi * hz * t)
        rows.append(dict(kind='source', speaker=f's{i}', wav=save(f's{i}.wav', x),
                         teacher=vector(f's{i}', 1)))
        x = x[:RATE].copy()
        start = i * 13600
        x[:start] = 0.
        mix += x
        sources.append(dict(speaker=f'm{i}', wav=save(f'm{i}.wav', x),
                            teacher=vector(f'm{i}', 2), activity=[[start, RATE]]))
    rows.append(dict(kind='meeting', near=save('near.wav', mix),
                     far=save('far.wav', mix * .72 + rng.normal(0, .005, RATE)), sources=sources))
    rows.append(dict(kind='noise', wav=save('noise.wav', rng.normal(0, .03, RATE))))
    ir = np.zeros(800)
    ir[[0, 240, 470]] = (.8, .25, -.12)
    rows.append(dict(kind='rir', wav=save('rir.wav', ir)))
    with (directory / 'manifest.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            item = dict(row)
            if 'sources' in row:
                item['sources'] = json.dumps(row['sources'])
            writer.writerow(item)
    return convert(directory / 'manifest.csv', directory / 'manifest.jsonl', stage=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    smoke = sub.add_parser('fixture', help='Create a synthetic smoke fixture')
    smoke.add_argument('directory', type=Path)
    check = sub.add_parser('validate', help='Validate local JSONL metadata and files')
    check.add_argument('manifest', type=Path)
    csv_cmd = sub.add_parser('convert', help='Convert local CSV metadata to JSONL')
    csv_cmd.add_argument('csv', type=Path)
    csv_cmd.add_argument('manifest', type=Path)
    for cmd in (check, csv_cmd):
        cmd.add_argument('--stage', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    try:
        if args.command == 'fixture':
            print(fixture(args.directory))
        elif args.command == 'convert':
            print(convert(args.csv, args.manifest, args.stage))
        else:
            ds = TrainingDataset(args.manifest, stage=args.stage, windows=4)
            print(f'Valid stage {ds.stage}: {ds.num_classes} classes, '
                  f'{sum(map(len, ds.bank.values()))} sources, {len(ds.meetings)} paired windows')
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
