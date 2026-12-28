import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from duoembed.data import TrainingDataset
from duoembed.prepare import convert, fixture


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = fixture(self.root)
        self.rows = [json.loads(line) for line in self.path.read_text().splitlines()]

    def dataset(self, rows, stage=1):
        tmp = self.root / 'alternate.jsonl'
        tmp.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return TrainingDataset(tmp, stage=stage, windows=4)

    def test_schema_and_determinism(self):
        ds = TrainingDataset(self.path, windows=8)
        expected = {'waveform': (16000,), 'clean': (2, 16000), 'teacher': (2, 192),
                    'frames': (2, 5), 'classes': (2,), 'overlap': ()}
        ex = ds[0]
        self.assertEqual({k: tuple(v.shape) for k, v in ex.items()}, expected)
        self.assertEqual(ds.class_names, ['source:s0', 'source:s1'])
        self.assertFalse(ds.initial_centers())
        for key, value in ex.items():
            self.assertEqual(value.dtype, {'classes': torch.long, 'overlap': torch.bool}.get(key, torch.float32))
            self.assertTrue(torch.isfinite(value).all())
            self.assertTrue(torch.equal(value, ds[0][key]))
        a = next(iter(DataLoader(ds, batch_size=8)))['waveform']
        ds.set_epoch(1)
        b = next(iter(DataLoader(ds, batch_size=8)))['waveform']
        self.assertFalse(torch.equal(a, b))
        with self.assertRaises(IndexError):
            ds[8]

    def test_paired_meetings(self):
        ds = TrainingDataset(self.path, windows=7, stage=2)
        self.assertEqual(ds.num_classes, 4)
        self.assertEqual(ds.class_names[:2], TrainingDataset(self.path).class_names)
        self.assertEqual(set(ds.initial_centers()), {2, 3})
        near, far = ds[2], ds[3]
        self.assertFalse(torch.equal(near['waveform'], far['waveform']))
        for key in ('clean', 'teacher', 'classes', 'frames', 'overlap'):
            self.assertTrue(torch.equal(near[key], far[key]))
        self.assertTrue(near['overlap'])
        self.assertEqual(near['frames'][1].tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(near['classes'].tolist(), [2, 3])
        torch.testing.assert_close(near['teacher'][0], ds.initial_centers()[2])
        self.assertEqual(ds[6]['classes'].tolist(), [2, 3])

    def test_optional_source_and_timing(self):
        meeting = self.rows[2]
        meeting['sources'] = meeting['sources'][:1]
        meeting['sources'][0]['activity'] = [[12000, 12399], [12800, 13200]]
        item = self.dataset(self.rows, stage=2)[2]
        self.assertFalse(item['overlap'])
        self.assertEqual(item['classes'].tolist(), [2, -1])
        self.assertEqual(item['frames'][0].tolist(), [0, 1, 0, 0, 0])
        for key in ('teacher', 'clean', 'frames'):
            self.assertFalse(item[key][1].any())

    def test_all_modes(self):
        ds = TrainingDataset(self.path, windows=500)
        kinds = set()
        for item in ds:
            present = item['classes'] >= 0
            self.assertTrue(torch.equal(present, item['teacher'].norm(dim=-1) > 0))
            if not present.any():
                kinds.add('noise' if item['waveform'].any() else 'silence')
            elif not present.all():
                kinds.add('solo')
            else:
                self.assertNotEqual(*item['classes'].tolist())
                if not item['overlap']:
                    kinds.add('switch')
                else:
                    x = item['clean'][1]
                    kinds.add('onset' if not x[:800].any() else 'offset' if not x[-800:].any() else 'full')
        self.assertEqual(kinds, {'noise', 'silence', 'solo', 'switch', 'onset', 'offset', 'full'})

    def test_conversion_no_clobber(self):
        csv = self.root / 'manifest.csv'
        path = convert(csv, self.root / 'newdir' / 'output.jsonl', stage=2)
        self.assertEqual(TrainingDataset(path, stage=2).num_classes, 4)
        with self.assertRaises(FileExistsError):
            convert(csv, path)
        with self.assertRaises(FileExistsError):
            fixture(self.root)
        csv.write_text('kind,wav\nsource,none.wav\n')
        target = self.root / 'failed.jsonl'
        with self.assertRaises(ValueError):
            convert(csv, target)
        self.assertFalse(target.exists())

    def test_bad_manifest(self):
        with self.assertRaisesRegex(ValueError, 'two distinct'):
            self.dataset(self.rows[:1])
        with self.assertRaisesRegex(ValueError, 'paired'):
            self.dataset(self.rows[:2], stage=2)
        for change in ({'start': -1}, {'end': 5}, {'wav': 'none.wav'}, {'extra': 1}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'jsonl:1:'):
                self.dataset([{**self.rows[0], **change}, self.rows[1]])
        self.rows[2]['sources'][1]['activity'] = [[10, 20], [19, 21]]
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            self.dataset(self.rows)
        for bad in (np.zeros(192), np.ones(15), np.full(192, np.nan)):
            np.save(self.root / 's0.npy', bad)
            with self.assertRaisesRegex(ValueError, 'teacher'):
                self.dataset(self.rows[:2])
