import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch

from duoembed import DuoEmbed, Output, export_weights, load_model
from duoembed.__main__ import infer
from duoembed.frontend import window_cmn
from duoembed.losses import AAMSoftmax, clean_targets, training_loss


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(41)

    def test_frontends(self):
        for profile in ('ears', 'canonical'):
            model = DuoEmbed(profile)
            waveforms = torch.randn(1, 16000)
            features = model.log_mel(waveforms)
            self.assertEqual(features.shape, (1, 100, 80))
            changed = waveforms.clone()
            changed[:, 8000:] = 0
            torch.testing.assert_close(features[:, :50], model.log_mel(changed)[:, :50])
            with torch.no_grad():
                out = model(waveforms, reconstruct=True)
                self.assertEqual(out.mel_hat.shape, (1, 2, 80, 100))
                self.assertEqual(out.frame_activity_logits.shape, (1, 2, 5))
                torch.testing.assert_close(out.embeddings.norm(dim=-1), torch.ones(1, 2))
                torch.testing.assert_close(out.embeddings, model.forward_features(window_cmn(features)).embeddings)
            with self.assertRaises(ValueError):
                model(torch.zeros(1, 15999))

    def test_load_export(self):
        for stage, profile in [(1, 'ears'), (2, 'canonical'), (3, 'ears')]:
            with tempfile.TemporaryDirectory() as tmp:
                src, dst = Path(tmp) / 'train.pt', Path(tmp) / 'inference.pt'
                model = DuoEmbed(profile)
                if stage == 3:
                    model.freeze_for_activity_calibration()
                config = dict(stage=stage, mel_profile=profile, unrelated='not exported')
                torch.save(dict(config=config, model=model.state_dict(), classes=['private'], optimizer={}), src)
                export_weights(src, dst)
                with self.assertRaises(FileExistsError):
                    export_weights(src, src)
                saved = torch.load(dst, map_location='cpu', weights_only=True)
                self.assertEqual(set(saved), {'format', 'model', 'config'})
                self.assertEqual(saved['config'], dict(stage=stage, mel_profile=profile))
                self.assertNotIn('aux_mel_head.weight', saved['model'])
                del saved
                loaded = load_model(dst)
                with torch.no_grad():
                    wav = torch.randn(1, 16000)
                    torch.testing.assert_close(model(wav), loaded(wav), rtol=0, atol=0)
                del model, loaded

    def test_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'in.wav', Path(tmp) / 'out.npz'
            with wave.open(str(src), 'wb') as stream:
                stream.setparams((1, 2, 16000, 0, 'NONE', ''))
                stream.writeframes(bytes(2 * 23999))
            infer(DuoEmbed().eval(), src, dst, batch_size=1)
            with np.load(dst, allow_pickle=False) as data:
                self.assertEqual(data['embeddings'].shape, (2, 2, 192))
                self.assertEqual(data['activity'].shape, (2, 2, 5))
                np.testing.assert_array_equal(data['start_samples'], [0, 4000])

    def test_shared_assignment_and_gradients(self):
        model, classifier = DuoEmbed(), AAMSoftmax(3)
        teacher = torch.randn(2, 2, 192)
        frames = torch.rand(2, 2, 5)
        ids = torch.tensor([[0, 1], [-1, 2]])
        clean = clean_targets(model, torch.randn(2, 2, 16000), ids)
        self.assertEqual(clean[1, 0].abs().sum().item(), 0)
        out = model(torch.randn(2, 16000), reconstruct=True)
        args = teacher, frames, clean, ids
        overlap = torch.tensor([True, False])
        total, terms, swap = training_loss(out, *args, overlap, classifier)
        reversed_loss, _, reverse = training_loss(out, *(x.flip(1) for x in args), overlap, classifier)
        torch.testing.assert_close(total, reversed_loss)
        self.assertTrue(torch.equal(swap, ~reverse))
        self.assertFalse(swap.requires_grad)
        torch.testing.assert_close(total, terms['distill'] + .5 * (terms['aam'] + terms['mel'])
                                   + terms['act'] + .1 * terms['sep'])
        total.backward()
        for p in (model.mask.weight, model.frame_act_head.output.weight, classifier.weight):
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0)

    def test_missing_ids_and_no_overlap(self):
        out = Output(torch.zeros(1, 2, 192), torch.zeros(1, 2, 5), torch.zeros(1, 2, 80, 100))
        loss, terms, swap = training_loss(out, *out, torch.full((1, 2), -1),
                                          torch.tensor([False]), AAMSoftmax(3), stage=2)
        self.assertFalse(swap.item())
        torch.testing.assert_close(loss, 1.5 * terms['act'])
