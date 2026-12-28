"""Small CPU jobs using generated fixture audio, never a real corpus."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from duoembed import export_weights, load_model
from duoembed.prepare import fixture
from duoembed.train import _lr, main


class TrainingTests(unittest.TestCase):
    def test_schedule(self):
        self.assertAlmostEqual(_lr(1, 48, 3e-4, 1e-5, 2), 1.5e-4)
        self.assertAlmostEqual(_lr(2, 48, 3e-4, 1e-5, 2), 3e-4)
        self.assertAlmostEqual(_lr(48, 48, 3e-4, 1e-5, 2), 1e-5)
        self.assertAlmostEqual(_lr(9, 9, 1e-4, 1e-5, 0), 1e-5)

    def test_resume_adapt_export(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            manifest = fixture(root / 'generated')
            s1, s2 = root / 'first', root / 'second'
            first, second = s1 / 'last.pt', s2 / 'last.pt'
            common = ['--manifest', str(manifest), '--windows', '4', '--batch-size', '4',
                      '--microbatch', '2', '--device', 'cpu', '--seed', '13']
            args = common + ['--stage', '1', '--epochs', '2', '--output', str(s1)]
            main(args + ['--stop-after', '1'])
            with self.assertRaisesRegex(ValueError, 'Existing run'):
                main(args)
            with self.assertRaisesRegex(ValueError, 'Resume'):
                main(args + ['--resume', str(first), '--seed', '99'])
            rows = main(args + ['--resume', str(first)])
            self.assertEqual([row['epoch'] for row in rows], [1, 2])
            self.assertEqual([json.loads(x) for x in (s1 / 'history.jsonl').read_text().splitlines()], rows)
            saved = torch.load(first, map_location='cpu', weights_only=True)
            self.assertEqual(int(saved['optimizer']['state'][0]['step']), 2)
            old_classes = saved['classes']
            del saved
            main(common + ['--stage', '2', '--epochs', '1', '--output', str(s2),
                           '--initialize', str(first), '--dev-manifest', str(manifest), '--dev-windows', '4'])
            saved = torch.load(second, map_location='cpu', weights_only=True)
            self.assertEqual(saved['classes'][:len(old_classes)], old_classes)
            self.assertGreater(len(saved['classes']), len(old_classes))
            self.assertEqual(int(saved['optimizer']['state'][0]['step']), 1)
            self.assertEqual(len(saved['optimizer']['param_groups']), 2)
            self.assertIn('activity_f1', saved['history'][0]['dev'])
            del saved
            inference = root / 'inference.pt'
            export_weights(second, inference)
            with torch.inference_mode():
                waveform = torch.randn(1, 16000)
                expected = load_model(second)(waveform)
                actual = load_model(inference)(waveform)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
