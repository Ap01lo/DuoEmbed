import tempfile
from pathlib import Path
import unittest
import torch
from safetensors import safe_open
from duoembed import DuoEmbed, export_weights, load_model


class ReleaseTests(unittest.TestCase):
    def test_clean_export(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            model = DuoEmbed().eval()
            original, weights = base / 'private.pt', base / 'model.safetensors'
            torch.save(dict(config=dict(stage=2, mel_profile='ears'),
                            classes=['private'], model=model.state_dict()), original)
            export_weights(original, weights)
            with safe_open(str(weights), framework='pt') as f:
                self.assertEqual(set(f.metadata()), {'stage', 'format', 'mel_profile'})
                self.assertFalse(any(k.startswith('aux_mel_head') for k in f.keys()))
            restored = load_model(weights)
            with torch.inference_mode():
                x = torch.randn(2, 16000)
                for a, b in zip(model(x)[:2], restored(x)[:2]):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
